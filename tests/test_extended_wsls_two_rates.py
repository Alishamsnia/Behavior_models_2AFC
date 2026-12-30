"""Scientific nesting, outcome routing, fit/flat-pool equivalence and figure tests."""
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import importlib
import json
import math
import multiprocessing
import pickle
import sys

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for directory in ('src', 'model_extensions', 'scripts', 'extra_tools'):
    sys.path.insert(0, str(ROOT / directory))

from extended_wsls_two_rates_v1 import (
    M1SessionTrials, decode_extended_wsls_two_rates_raw_parameters as decode,
    encode_extended_wsls_two_rates_constrained_parameters as encode,
    evaluate_extended_wsls_two_rates_session as evaluate,
    evaluate_extended_wsls_two_rates_mouse_objective as objective,
    load_extended_wsls_two_rates_model_registry as load,
)
from extended_wsls_v1 import (
    decode_extended_wsls_raw_parameters as old_decode,
    evaluate_extended_wsls_session as old_evaluate,
    load_extended_wsls_model_registry as old_load,
)
from extended_wsls_two_rates_v1.fit import (
    fit_extended_wsls_two_rates_single_initialization as fit_one,
    fit_extended_wsls_two_rates_all_initializations as fit_all,
)
from m0_sensory_v1.model.fit import LBFGSSettings
from extended_wsls_two_rates_sliding_window_v1 import analysis as figures
import flat_start_pool_two_rate_wsls as flat
import run_extended_wsls_two_rates_sliding_window as runner


def flat_source_hash():
    from extended_wsls_two_rates_v1.resume import implementation_sha256
    return implementation_sha256()


def session(categories=(0, 0, 1, 1, 0, 1), choices=(0, 1, 1, 0, 0, 0), feedback=None, role='train', sid='s1'):
    n = len(categories)
    return M1SessionTrials(mouse_id='mouse', session_id=sid,
        duration_s=torch.ones(n, dtype=torch.float64),
        category_long=torch.tensor(categories, dtype=torch.float64),
        choice_long=torch.tensor(choices, dtype=torch.float64),
        feedback_valid=torch.tensor([True]*n if feedback is None else feedback, dtype=torch.bool),
        split_role=role)


def raw(win=.2, loss=.7):
    return encode(torch.tensor([.03, .09, math.log(win/(1-win)), math.log(loss/(1-loss))], dtype=torch.float64))


def small_registry():
    r = load()
    # Test-only tolerances: exercise winner/finalization paths cheaply; production is unchanged.
    return replace(r, convergence=replace(r.convergence,
        stable_training_window_epochs=1, gradient_norm_tolerance=100., meaningful_improvement_tolerance=100.))


def settings():
    return LBFGSSettings(maximum_steps=2, learning_rate=1., history_size=10,
        maximum_evaluations_per_step=20, tolerance_grad=1e-9, tolerance_change=1e-12,
        line_search_fn='strong_wolfe')


@pytest.mark.parametrize('suffix', ['', '_mc06', '_mc07', '_mc16', '_mc17', '_yh24lg'])
def test_eight_starts_subject_registry_and_optimizer_parity(suffix):
    r = load(ROOT / f'config/extended_wsls_two_rates_v1{suffix}.json')
    old = old_load(ROOT / f'config/extended_wsls_v1{suffix}.json')
    assert len(r.initializations) == 8
    assert r.parameter_order == ('ell_short', 'ell_long', 'a_win', 'a_loss')
    assert r.fitting == type(r.fitting)(**vars(old.fitting))
    assert vars(r.convergence) == vars(old.convergence)
    for a, b in zip(r.initializations, old.initializations):
        assert (a.ell_short, a.ell_long) == (b.ell_short, b.ell_long)
        assert a.a_win == b.a
    grid = [.02, .05, .1, .2, .35, .5, .7, .9]
    assert np.allclose(sorted(x.alpha_win for x in r.initializations), grid)
    assert np.allclose(sorted(x.alpha_loss for x in r.initializations), grid)
    assert sum(abs(x.alpha_win-x.alpha_loss) < 1e-12 for x in r.initializations) == 2


def test_parameter_roundtrip_and_invalid_values():
    x = raw()
    assert torch.allclose(encode(decode(x).as_tensor()), x)
    assert decode(x).alpha_win.item() == pytest.approx(.2)
    assert decode(x).alpha_loss.item() == pytest.approx(.7)
    with pytest.raises(ValueError):
        decode(torch.zeros(3))
    with pytest.raises(ValueError):
        decode(torch.tensor([0., 0., float('nan'), 0.]))


def test_manual_outcome_updates_and_feedback_gate():
    s = session(feedback=[True, True, False, True, True, True])
    ev = evaluate(s, decode(raw()), load().task_moments)
    value = .5
    for i, (category, choice, feedback) in enumerate(zip(s.category_long, s.choice_long, s.feedback_valid)):
        assert ev.predictions.prior_long[i] == pytest.approx(value)
        if feedback:
            rate = .2 if choice == category else .7
            value += rate*(float(category)-value)
        assert ev.predictions.post_update_prior_long[i] == pytest.approx(value)


@pytest.mark.parametrize('alpha', [.02, .35, .9])
def test_tied_rates_reproduce_original_predictions_loss_and_gradients(alpha):
    s = session(choices=(0, 1, float('nan'), 0, 0, 0), feedback=[True,True,False,True,True,True])
    old_raw = raw(alpha, alpha)[:3].detach().requires_grad_(True)
    new_raw = raw(alpha, alpha).detach().requires_grad_(True)
    old = old_evaluate(s, old_decode(old_raw), load().task_moments)
    new = evaluate(s, decode(new_raw), load().task_moments)
    for field in ('prior_long','post_update_prior_long','probability_long'):
        assert torch.allclose(getattr(old.predictions, field), getattr(new.predictions, field), atol=0, rtol=0, equal_nan=True)
    assert old.negative_log_likelihood == new.negative_log_likelihood
    go, = torch.autograd.grad(old.negative_log_likelihood, old_raw)
    gn, = torch.autograd.grad(new.negative_log_likelihood, new_raw)
    assert torch.allclose(go[:2], gn[:2], atol=1e-13, rtol=1e-13)
    assert go[2].item() == pytest.approx((gn[2]+gn[3]).item(), abs=1e-13)


def test_no_sensory_dependence_and_choice_update_occurs_after_prediction():
    s = session()
    p = decode(raw())
    base = evaluate(s, p, load().task_moments)
    changed = replace(s, duration_s=torch.tensor([float('nan'), 0, -1, 100, .002, .3], dtype=torch.float64))
    assert torch.equal(base.predictions.probability_long, evaluate(changed, p, load().task_moments).predictions.probability_long)
    choices = s.choice_long.clone(); choices[2] = 0
    next_ev = evaluate(replace(s, choice_long=choices), p, load().task_moments)
    assert torch.equal(base.predictions.probability_long[:3], next_ev.predictions.probability_long[:3])
    assert base.predictions.prior_long[3] != next_ev.predictions.prior_long[3]
    assert evaluate(s, p, load().task_moments).predictions.prior_long[0] == .5


def test_undefined_feedback_outcome_is_rejected_and_omission_without_feedback_carries():
    bad = session(choices=(float('nan'), 1, 1, 0, 0, 0))
    with pytest.raises(ValueError, match='Outcome-specific'):
        evaluate(bad, decode(raw()), load().task_moments)
    good = replace(bad, feedback_valid=torch.tensor([False, True, True, True, True, True]))
    ev = evaluate(good, decode(raw()), load().task_moments)
    assert ev.predictions.prior_long[1] == .5
    assert ev.valid_trial_count == 5
    assert not ev.predictions.feedback_update_mask[0]


def test_autograd_and_session_order_and_test_lock():
    r = load(); x = raw().requires_grad_(True)
    fn = lambda values: objective([session()], values, r.task_moments).loss
    assert torch.autograd.gradcheck(fn, (x,), atol=1e-5, rtol=1e-4)
    first, second = session(), session(sid='s2')
    a = objective([first, second], x, r.task_moments)
    b = objective([second, first], x, r.task_moments)
    assert a.loss == b.loss
    with pytest.raises(ValueError, match='test'):
        objective([session(role='test')], x, r.task_moments)


def test_missing_outcome_has_zero_differentiable_objective_when_unscored():
    s = session(choices=[float('nan')]*6, feedback=[False]*6)
    x = raw().requires_grad_(True)
    ev = evaluate(s, decode(x), load().task_moments)
    assert ev.negative_log_likelihood.item() == 0
    ev.negative_log_likelihood.backward()
    assert torch.equal(x.grad, torch.zeros_like(x))


@pytest.mark.parametrize('strategy', ['lbfgs', 'adam', 'hybrid'])
def test_fitting_records_four_coordinates_and_finite_gradients(strategy):
    r=small_registry()
    result = fit_one([session()], [session(role='validation')], r, r.initializations[0],
        optimizer_strategy=strategy, lbfgs_settings=settings(), max_epochs_override=2, adam_warmup_epochs=2)
    assert result.exception_message is None
    assert len(result.best_raw_parameters) == 4
    assert math.isfinite(result.gradient_norm_at_restored_best)
    assert all(len(row.constrained_parameters_after_step) == 4 for row in result.history)


def test_multistart_winner_training_only_and_parallel_determinism():
    r=small_registry()
    kwargs=dict(optimizer_strategy='lbfgs', lbfgs_settings=settings(), cpu_threads_per_worker=1)
    a=fit_all([session()], [session(role='validation')], r, parallel_workers=1, **kwargs)
    b=fit_all([session()], [session(role='validation')], r, parallel_workers=2, **kwargs)
    assert a.as_dict() == b.as_dict()
    winner=next(run for run in a.runs if run.start_id==a.winner_start_id)
    assert winner.recalculated_best_training_mean_nll == min(run.recalculated_best_training_mean_nll for run in a.runs if run.converged)
    c=fit_all([session()], [session(choices=(1,1,0,0,1,1), role='validation')], r, parallel_workers=1, **kwargs)
    assert c.winner_start_id==a.winner_start_id
    assert [run.best_raw_parameters for run in c.runs]==[run.best_raw_parameters for run in a.runs]


def test_flat_spawn_task_is_identical_to_direct_fit_and_roundtrips(tmp_path):
    r=small_registry(); kwargs=dict(optimizer_strategy='lbfgs', lbfgs_settings=settings(), cpu_threads_per_worker=1)
    data=tmp_path/'data.pkl'
    flat._atomic_pickle(([session()], [session(role='validation')], r, kwargs), data)
    cache=tmp_path/'start.pkl'; meta={'start_id':3,'context':'exact','source_code_sha256':flat_source_hash()}
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context('spawn'), initializer=flat._worker_init) as pool:
        result=pool.submit(flat.compute_start,'extended_wsls_two_rates',str(data),3,str(cache),meta).result(timeout=90)
    assert result[:3]==('extended_wsls_two_rates',str(data),3)
    saved=pickle.loads(cache.read_bytes())
    assert saved['meta']==meta
    direct=fit_one([session()], [session(role='validation')], r, r.initializations[2], optimizer_strategy='lbfgs', lbfgs_settings=settings())
    assert saved['run'].as_dict()==direct.as_dict()
    path=tmp_path/'fit_result.json'; path.write_text(json.dumps(direct.as_dict()))
    assert flat.run_from_json('extended_wsls_two_rates', path).as_dict()==direct.as_dict()


def test_figure_diagnostics_include_both_rates(tmp_path):
    r=small_registry()
    fit=fit_all([session()], [session(role='validation')], r, optimizer_strategy='lbfgs',lbfgs_settings=settings())
    files=figures._fit_history_figures(fit.as_dict(),tmp_path)
    for names in files.values():
        assert all((tmp_path/name).is_file() for name in names)
    for name in ('best_parameters_by_start.csv','parameter_history.csv'):
        frame=pd.read_csv(tmp_path/name)
        assert {'a_win','a_loss','alpha_win','alpha_loss'}.issubset(frame.columns)
        assert np.allclose(frame.alpha_win,1/(1+np.exp(-frame.a_win)))
        assert np.allclose(frame.alpha_loss,1/(1+np.exp(-frame.a_loss)))


def test_resume_context_ignores_worker_count_but_detects_optimizer_and_raw_changes(monkeypatch):
    from types import SimpleNamespace
    from m0_sliding_window_v1 import build_sliding_windows
    assignments=pd.DataFrame({'mouse_id':['mouse']*13,'session_id':[str(i) for i in range(13)],'chronological_rank':range(1,14)})
    window=build_sliding_windows(assignments)[0]
    monkeypatch.setattr(sys,'argv',['runner','--raw-data-root','/tmp','--registry',str(ROOT/'config/extended_wsls_two_rates_v1.json'),'--sliding-only'])
    args=runner._parse_args(); prep=SimpleNamespace(source_sha256=('raw1',))
    context=runner.window_run_context(prep,window,args)
    args.rolling_workers=1
    assert runner.window_run_context(prep,window,args)==context
    args.lbfgs_max_steps+=1
    assert runner.window_run_context(prep,window,args)!=context
    args.lbfgs_max_steps-=1; prep.source_sha256=('raw2',)
    assert runner.window_run_context(prep,window,args)!=context


def synthetic_prepared():
    from m0_sliding_window_v1.experiment import PreparedSlidingData
    assignments=pd.DataFrame({'mouse_id':['mouse']*14,'session_id':[f's{i:02d}' for i in range(14)],'chronological_rank':range(1,15)})
    rows=[]
    for rank, sid in enumerate(assignments.session_id):
        for t,(category, choice) in enumerate(zip([0,0,1,1,0,1],[0,1,1,0,0,0])):
            rows.append({'mouse_id':'mouse','session_id':sid,'session_date':f'2025-01-{rank+1:02d}',
                'trial_index':t+1,'duration_s':.2 if category==0 else .8,
                'category_long':category,'choice_long':choice,'feedback_valid':True,
                'true_block':'S' if t<3 else 'L','block_index':1 if t<3 else 2,
                'experiment_partition':'prefix'})
    frame=pd.DataFrame(rows)
    return PreparedSlidingData('mouse',assignments,frame,{},pd.DataFrame({'session_id':assignments.session_id}),('synthetic',),('synthetic-sha',))


def test_flat_scheduler_two_windows_finalize_figures_global_and_resume(tmp_path, monkeypatch):
    prep=synthetic_prepared(); r=small_registry()
    monkeypatch.setattr(runner,'prepare_sliding_data',lambda *args:prep)
    monkeypatch.setattr(runner,'load_extended_wsls_two_rates_model_registry',lambda *args:r)
    monkeypatch.setattr(sys,'argv',['pool','MC08','extended_wsls_two_rates','--workers','2',
        '--cache-dir',str(tmp_path/'cache'),'--sliding-output-dir',str(tmp_path/'results'),
        '--runner-arg=--lbfgs-max-steps=2'])
    assert flat.main()==0
    windows=runner.build_sliding_windows(prep.assignments)
    root=tmp_path/'results'/r.model_id/'mouse'/'full_session_matched_v1'
    for window in windows:
        directory=root/window.directory_name
        summary=json.loads((directory/'fit_result.json').read_text())
        assert len(summary['runs'])==8
        assert summary['winner_start_id'] is not None
        manifest=json.loads((directory/'window_manifest.json').read_text())
        assert manifest['flat_pool_execution']['workers']==2
        assert manifest['winner_fitted_alpha_win'] != manifest['winner_fitted_alpha_loss']
        predictions=pd.read_csv(directory/'trial_predictions.csv')
        assert {'fitted_alpha_win','fitted_alpha_loss'}.issubset(predictions.columns)
        assert set(predictions.loc[predictions.split_role=='test','session_id'])=={window.test_session_id}
        assert figures.figure_outputs_are_current(directory/'extended_wsls_two_rates_figures')
    runner._generate_sliding_global_figures(root,windows)
    assert (root/'global_figures').is_dir()
    mtimes=[(root/w.directory_name/'fit_result.json').stat().st_mtime_ns for w in windows]
    assert flat.main()==0
    assert mtimes==[(root/w.directory_name/'fit_result.json').stat().st_mtime_ns for w in windows]
    # Missing artifacts cause post-processing regeneration, without rerunning optimizers.
    directory=root/windows[0].directory_name
    missing=directory/'extended_wsls_two_rates_figures'/'parameter_trajectories.png'
    missing.unlink()
    assert not figures.figure_outputs_are_current(missing.parent)
    (directory/'trial_predictions.csv').unlink()
    assert flat.main()==0
    assert missing.is_file() and (directory/'trial_predictions.csv').is_file()


def test_legacy_probability_space_averaging_handles_saturated_finite_logits():
    from extended_wsls_two_rates_sliding_window_v1.experiment import aggregate_extended_wsls_two_rates_session_initializations as aggregate
    prep=synthetic_prepared(); windows=runner.build_sliding_windows(prep.assignments)
    winners={w.window_id:[.03,.09,1000.,-1000.] for w in windows}
    out=aggregate(prep.assignments,windows,winners)
    assert np.isfinite(out.initial_a_win).all() and np.isfinite(out.initial_a_loss).all()
    assert np.allclose(out.initial_a_win,1000.) and np.allclose(out.initial_a_loss,-1000.)


def test_fit_manifest_binds_exact_artifact_and_invalidates_before_replace(tmp_path, monkeypatch):
    r=load(); fit_path=tmp_path/'fit_result.json'; manifest_path=tmp_path/'window_manifest.json'
    old={'runs':[{'value':'old'}]}; runner._atomic_json(old,fit_path)
    previous={'status':'complete','fit_result_sha256':__import__('hashlib').sha256(fit_path.read_bytes()).hexdigest()}
    runner._atomic_json(previous,manifest_path)
    assert not runner.fit_artifact_is_stale(fit_path,old,previous)
    replacement={'runs':[{'value':'new'}]}
    # Model interruption exactly between invalidating completion and replacing the fit.
    original=runner._atomic_json
    def interrupt(payload,path):
        if path==fit_path:
            raise RuntimeError('simulated interruption')
        original(payload,path)
    monkeypatch.setattr(runner,'_atomic_json',interrupt)
    with pytest.raises(RuntimeError,match='simulated'):
        runner.save_fit_pending_outputs(replacement,fit_path,manifest_path,r,{'settings':'new'},False,{})
    pending=json.loads(manifest_path.read_text())
    assert pending['status']=='fitted_pending_outputs'
    assert runner.fit_artifact_is_stale(fit_path,old,pending)
    monkeypatch.setattr(runner,'_atomic_json',original)
    digest=runner.save_fit_pending_outputs(replacement,fit_path,manifest_path,r,{'settings':'new'},False,{})
    pending=json.loads(manifest_path.read_text())
    assert pending['fit_result_sha256']==digest
    assert not runner.fit_artifact_is_stale(fit_path,replacement,pending)
    # New fit cannot be accepted under the prior complete record after a crash.
    assert runner.fit_artifact_is_stale(fit_path,replacement,previous)


def test_pinned_code_mismatch_is_rejected_in_window_worker(monkeypatch):
    from extended_wsls_two_rates_v1 import resume
    with pytest.raises(RuntimeError,match='changed'):
        runner._initialize_window_worker(1,'not-the-current-source')
    current=resume.pin_implementation()
    monkeypatch.setattr(resume,'implementation_sha256',lambda:current+'changed')
    with pytest.raises(RuntimeError,match='changed'):
        resume.verified_implementation_sha256()
    monkeypatch.undo()
    resume.pin_implementation()
