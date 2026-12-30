"""Fixed neutral internal bias, with unchanged free-mode fitting and isolated outputs."""
from dataclasses import asdict, replace
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from test_m5_joint_history import raw_parameters, session
from test_m5_sources_and_runner import fixture
from m5_joint_history_v1 import MODEL_ID, FIXED_KAPPA_MODEL_ID
from m5_joint_history_v1.analysis import allocation_diagnostics, parameter_history, predictions_for_frames
from m5_joint_history_v1.fit import FitSettings, fit, optimize_block, optimize_weights, stationarity
from m5_joint_history_v1.model import ModelSettings, Objective, histories, readout
from m5_joint_history_v1.parameters import Checkpoint, free_parameter_order
from m5_joint_history_v1.registry import load_registry
from m5_joint_history_v1.sources import assemble_and_embed, file_sha256, load_window_sources, verify_fixed_embeddings

torch.set_num_threads(1)
DT = torch.float64
FREE_CONFIG = ROOT/'config/m5_joint_dynamic_wslsHist_action_hist_v1.json'
FIXED_CONFIG = ROOT/'config/m5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1_v1.json'


def registries():
    return load_registry(FREE_CONFIG), load_registry(FIXED_CONFIG)


def objects():
    free, fixed = registries()
    point = Checkpoint(tuple(raw_parameters().tolist()), (.3, .2)).with_kappa_mode('fixed_one')
    sessions = [session()]
    parent = Objective(sessions, free.sensory.task_moments, free.model_settings)
    restricted = Objective(sessions, fixed.sensory.task_moments, fixed.model_settings)
    return parent, restricted, point


def tiny_settings(registry):
    return replace(registry.fit_settings, maximum_cycles=1, grid_divisions=2,
                   weight_steps=2, sensory_steps=1, action_steps=1, wsls_steps=1, dynamic_steps=1)


def test_neutral_predictions_priors_losses_and_other_gradients_are_unchanged():
    parent, restricted, point = objects()
    loss1, result1 = parent.evaluate(point.raw_tensor(), point.weight_tensor())
    loss2, result2 = restricted.evaluate(point.raw_tensor(), point.weight_tensor())
    torch.testing.assert_close(loss1, loss2, rtol=0, atol=0)
    for name in ('probability_long', 'prior_long', 'per_trial_nll', 'non_lapse_probability_long'):
        torch.testing.assert_close(result1[0][name], result2[0][name], rtol=0, atol=0, equal_nan=True)
    raw = point.raw_tensor().requires_grad_(True)
    gradient, = torch.autograd.grad(restricted.evaluate(raw, point.weight_tensor())[0], raw)
    assert gradient[4].item() == 0.
    assert torch.isfinite(gradient).all() and gradient[:4].abs().sum() > 0
    parent_raw = point.raw_tensor().requires_grad_(True)
    parent_weights = point.weight_tensor().requires_grad_(True)
    fixed_raw = point.raw_tensor().requires_grad_(True)
    fixed_weights = point.weight_tensor().requires_grad_(True)
    pg = torch.autograd.grad(parent.evaluate(parent_raw, parent_weights)[0], (parent_raw, parent_weights))
    fg = torch.autograd.grad(restricted.evaluate(fixed_raw, fixed_weights)[0], (fixed_raw, fixed_weights))
    indices = [i for i in range(10) if i != 4]
    torch.testing.assert_close(fg[0][indices], pg[0][indices], rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(fg[1], pg[1], rtol=1e-10, atol=1e-12)
    assert pg[0][4].abs() > 1e-8 and fg[0][4] == 0
    direct_raw = point.raw_tensor().requires_grad_(True)
    direct_parameters = parent.parameters(direct_raw)
    direct_states = histories(parent.sessions[0], direct_parameters, parent.settings)
    direct = readout(parent.sessions[0], direct_parameters, point.weight_tensor(), direct_states,
                     parent.moments, restricted.settings)
    direct_grad, = torch.autograd.grad(direct['negative_log_likelihood'], direct_raw)
    assert direct_grad[4] == 0
    with pytest.raises(ValueError, match='exactly zero'):
        restricted.evaluate(raw_parameters(), point.weight_tensor())
    p = parent.parameters(raw_parameters())
    with pytest.raises(ValueError, match='kappa exactly'):
        readout(parent.sessions[0], p, point.weight_tensor(), histories(parent.sessions[0], p, parent.settings),
                parent.moments, restricted.settings)


def test_legacy_serialization_and_fixed_checkpoint_corruption():
    old = Checkpoint(tuple(raw_parameters().tolist()), (.2, .3))
    assert set(old.as_dict()) == {'raw', 'weights', 'mode'}
    assert Checkpoint.from_dict(old.as_dict()) == old
    fixed = old.with_kappa_mode('fixed_one')
    assert fixed.raw[:4] == old.raw[:4] and fixed.raw[5:] == old.raw[5:]
    assert fixed.raw[4] == 0 and fixed.weights == old.weights
    assert Checkpoint.from_dict(fixed.as_dict()) == fixed
    corrupted = fixed.as_dict(); corrupted['raw'][4] = .01
    with pytest.raises(ValueError, match='exactly zero'):
        Checkpoint.from_dict(corrupted)
    assert len(free_parameter_order()) == 12
    assert len(free_parameter_order('fixed_one')) == 11
    assert 'kappa' not in free_parameter_order('fixed_one')


def test_stationarity_ignores_a_nonzero_gradient_in_the_forbidden_direction():
    class Quadratic:
        settings = ModelSettings(kappa_mode='fixed_one')
        def evaluate(self, raw, weights, **kwargs):
            return raw.square().sum() + 1000*raw[4] + (weights-.25).square().sum(), ()
        def parameters(self, raw):
            return SimpleNamespace(alpha_action=raw.new_tensor(.5), alpha_wsls=raw.new_tensor(.5))
    point = Checkpoint((0.,)*10, (.25, .25), kappa_mode='fixed_one')
    assert stationarity(Quadratic(), point)['maximum'] == 0.


def test_fixed_sensory_optimizer_has_four_coordinates_and_fit_never_changes_kappa():
    _, objective, initial = objects()
    settings = tiny_settings(registries()[1])
    sizes = []
    original = torch.optim.LBFGS
    def optimizer(parameters, **kwargs):
        sizes.extend(p.numel() for p in parameters)
        return original(parameters, **kwargs)
    with patch('torch.optim.LBFGS', side_effect=optimizer):
        point, visit = optimize_block(objective, initial, 'sensory', settings)
    assert sizes == [4]
    assert visit.get('exception_message') is None
    assert point.raw[4] == 0. and point.kappa_mode == 'fixed_one'
    assert any(point.raw[i] != initial.raw[i] for i in range(4))
    refs = {'action': replace(initial, weights=(1., 0.)), 'sensory': replace(initial, mode='sensory_only')}
    result = fit(objective, initial, refs, settings)
    assert result['failures'] == []
    assert result['reference_guarantee_passed']
    assert result['recalculated_best_training_mean_nll'] <= min(r['mean_nll'] for r in result['references'].values())+1e-10
    for record in [result['initial_checkpoint'], result['best_checkpoint'], result['working_checkpoint']]:
        saved = Checkpoint.from_dict(record)
        assert saved.kappa_mode == 'fixed_one' and saved.raw[4] == 0.
    for visit in result['visits']:
        for event in visit.get('events', []):
            assert event['checkpoint']['kappa_mode'] == 'fixed_one'
            assert event['checkpoint']['raw'][4] == 0.
    assert result['optimization_policy']['repeated_blocks'] == ['sensory', 'action', 'wsls', 'dynamic', 'weights']
    assert not result['optimization_policy']['final_joint_optimization']


def test_cross_mode_points_are_rejected_even_when_numerically_neutral():
    _, objective, point = objects()
    free_tag = point.with_kappa_mode('free')
    settings = tiny_settings(registries()[1])
    operations = [lambda: fit(objective, free_tag, {'ref': point}, settings),
                  lambda: fit(objective, point, {'ref': free_tag}, settings),
                  lambda: optimize_block(objective, free_tag, 'sensory', settings),
                  lambda: optimize_weights(objective, free_tag, settings),
                  lambda: stationarity(objective, free_tag),
                  lambda: allocation_diagnostics(objective, replace(free_tag, mode='sensory_only'))]
    for operation in operations:
        with pytest.raises(ValueError, match='kappa_mode'):
            operation()
    frame = pd.DataFrame()
    with pytest.raises(ValueError, match='kappa_mode'):
        predictions_for_frames([frame], free_tag, registries()[1])
    with pytest.raises(ValueError, match='kappa_mode'):
        parameter_history({'visits': [{'events': [{'checkpoint': free_tag.as_dict()}]}]}, registries()[1])


def test_all_fixed_registries_preserve_optimization_and_source_policies():
    for config in (ROOT/'config').glob('m5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1_v1*.json'):
        fixed = load_registry(config)
        free = load_registry(config.with_name(config.name.replace('_kappa_fixed_1_v1', '_v1')))
        assert fixed.model_id == FIXED_KAPPA_MODEL_ID and free.model_id == MODEL_ID
        assert asdict(fixed.fit_settings) == asdict(free.fit_settings)
        assert fixed.include_sensory_reference == free.include_sensory_reference
        assert fixed.unconverged_source_policy == free.unconverged_source_policy
        assert replace(fixed.model_settings, kappa_mode='free') == free.model_settings
        assert {k:file_sha256(v.config_path) for k,v in fixed.sources.items()} == {k:file_sha256(v.config_path) for k,v in free.sources.items()}


def test_registry_rejects_ambiguous_mode_and_identity(tmp_path):
    original = json.loads(FREE_CONFIG.read_text())
    for mode in ('fixed_one', 'fixed_two', None, False, []):
        config = tmp_path/'bad.json'
        config.write_text(json.dumps({**original, 'kappa_mode': mode}))
        with pytest.raises(ValueError):load_registry(config)
    config.write_text(json.dumps({**original, 'model_id': FIXED_KAPPA_MODEL_ID}))
    with pytest.raises(ValueError):load_registry(config)


def test_fixed_source_audit_preserves_free_donor_checks_and_rescores_projection(tmp_path):
    free, fixed = registries()
    prepared, window, _ = fixture(free, tmp_path/'sources')
    sources = load_window_sources(tmp_path/'sources', prepared, window, fixed)
    initial, refs = assemble_and_embed(sources, kappa_mode='fixed_one')
    frames = [prepared.frame(s, 'full', 'train') for s in window.training_session_ids]
    from m0_sensory_v1.model.m1_session import m1_session_trials_from_frame
    obj = Objective([m1_session_trials_from_frame(f, split_role='train') for f in frames], fixed.sensory.task_moments, fixed.model_settings)
    original, projected = verify_fixed_embeddings(obj, refs, sources)
    assert set(original) == set(projected) == {'sensory', 'action', 'wsls', 'dynamic'}
    assert all(v['passed'] and v['original_donor_kappa'] == pytest.approx(1.1) for v in projected.values())
    assert any(abs(v['projected_training_mean_nll']-v['saved_donor_training_mean_nll']) > 1e-8 for v in projected.values())
    # Fallback eligibility must not disable validation of the M0 initializer.
    _, without_sensory = assemble_and_embed(sources, include_sensory=False, kappa_mode='fixed_one')
    all_donors, enabled = verify_fixed_embeddings(obj, without_sensory, sources)
    assert set(all_donors) == {'sensory', 'action', 'wsls', 'dynamic'}
    assert set(enabled) == {'action', 'wsls', 'dynamic'}
    original_probability = sources['sensory'].predictions.loc[0, 'model_probability_long']
    sources['sensory'].predictions.loc[0, 'model_probability_long'] += .01
    with pytest.raises(ValueError, match='boundary predictions'):
        verify_fixed_embeddings(obj, without_sensory, sources)
    sources['sensory'].predictions.loc[0, 'model_probability_long'] = original_probability
    changed = dict(refs); raw = list(changed['action'].raw);raw[0]+=.01
    changed['action'] = replace(changed['action'], raw=tuple(raw))
    with pytest.raises(ValueError, match='more than kappa'):
        verify_fixed_embeddings(obj, changed, sources)
    sources['action'].predictions.loc[0, 'model_probability_long'] += .01
    with pytest.raises(ValueError, match='boundary predictions'):
        verify_fixed_embeddings(obj, refs, sources)


def test_full_fixed_window_isolated_outputs_audit_export_resume_and_free_sibling(tmp_path):
    free, fixed = registries()
    prepared, window, _ = fixture(free, tmp_path/'sources')
    spec = importlib.util.spec_from_file_location('fixed_m5_runner',ROOT/'scripts/run_m5_joint_dynamic_wslsHist_action_hist_sliding_window.py')
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    args=SimpleNamespace(source_results_dir=tmp_path/'sources',output_dir=tmp_path/'outputs',overwrite=False,resume=False)
    settings=tiny_settings(fixed)
    before={str(p):file_sha256(p) for p in (tmp_path/'sources').rglob('*') if p.is_file()}
    old_manifest=runner.run_window(prepared,window,free,args,settings)
    parent_dir=args.output_dir/MODEL_ID/'MC08/full_session_matched_v1'/window.directory_name
    parent_before={str(p):file_sha256(p) for p in parent_dir.rglob('*') if p.is_file()}
    manifest=runner.run_window(prepared,window,fixed,args,settings)
    output=args.output_dir/FIXED_KAPPA_MODEL_ID/'MC08/full_session_matched_v1'/window.directory_name
    assert output != parent_dir and manifest['model_id'] == FIXED_KAPPA_MODEL_ID
    assert manifest['number_of_free_parameters'] == 11 and manifest['fixed_parameters'] == {'kappa':1.}
    assert manifest['best_checkpoint']['kappa_mode']=='fixed_one'
    assert 'reference_projection.json' in manifest['artifact_sha256']
    result=json.loads((output/'fit_result.json').read_text())
    assert result['optimization_policy']==json.loads((parent_dir/'fit_result.json').read_text())['optimization_policy']
    assert result['reference_equivalence']['scope']=='original_free_kappa_donors_before_projection'
    projected=json.loads((output/'reference_projection.json').read_text())['references']
    for name,ref in result['references'].items():
        assert ref['mean_nll']==pytest.approx(projected[name]['projected_training_mean_nll'],abs=1e-12)
    predictions=pd.read_csv(output/'trial_predictions.csv')
    assert predictions.fitted_kappa.eq(1.).all() and predictions.model_kappa_fixed.all()
    assert predictions.model_id.eq(FIXED_KAPPA_MODEL_ID).all()
    assert set(predictions.split_role)=={'train','validation','test'}
    history=pd.read_csv(output/'parameter_history.csv')
    assert history.kappa.eq(1.).all()
    assert before=={str(p):file_sha256(p) for p in (tmp_path/'sources').rglob('*') if p.is_file()}
    assert parent_before=={str(p):file_sha256(p) for p in parent_dir.rglob('*') if p.is_file()}
    args.resume=True
    assert runner.run_window(prepared,window,fixed,args,settings)==manifest
    assert runner.run_window(prepared,window,free,args,settings)==old_manifest
    path=output/'reference_projection.json';saved=path.read_bytes();path.write_text('{}')
    with pytest.raises(RuntimeError,match='stale'):
        runner.run_window(prepared,window,fixed,args,settings)
    path.write_bytes(saved)
    assert runner.run_window(prepared,window,fixed,args,settings)==manifest
    manifest_path=output/'window_manifest.json'
    original_manifest=manifest_path.read_bytes()
    # Neither removing an audit from both the manifest and disk nor modifying
    # unchecksummed identity metadata may turn an incomplete run into a resume.
    path.unlink()
    missing_projection=json.loads(original_manifest)
    missing_projection['artifact_sha256'].pop('reference_projection.json')
    manifest_path.write_text(json.dumps(missing_projection))
    with pytest.raises(RuntimeError,match='stale'):
        runner.run_window(prepared,window,fixed,args,settings)
    path.write_bytes(saved);manifest_path.write_bytes(original_manifest)
    for field,value in [('model_id',MODEL_ID),('kappa_mode','free'),('number_of_free_parameters',12),
                        ('fixed_parameters',{}),('free_parameter_order',[]),
                        ('best_checkpoint',{**manifest['best_checkpoint'],'kappa_mode':'free'})]:
        changed=json.loads(original_manifest);changed[field]=value
        manifest_path.write_text(json.dumps(changed))
        with pytest.raises(RuntimeError,match='stale'):
            runner.run_window(prepared,window,fixed,args,settings)
    manifest_path.write_bytes(original_manifest)
    visit=next((output/'visits').glob('*.json'));visit_saved=visit.read_bytes()
    changed=json.loads(original_manifest)
    changed['artifact_sha256'].pop(visit.relative_to(output).as_posix());visit.unlink()
    manifest_path.write_text(json.dumps(changed))
    with pytest.raises(RuntimeError,match='stale'):
        runner.run_window(prepared,window,fixed,args,settings)
    visit.write_bytes(visit_saved);manifest_path.write_bytes(original_manifest)
    assert runner.run_window(prepared,window,fixed,args,settings)==manifest
    args.resume=False;args.overwrite=True
    runner.run_window(prepared,window,fixed,args,settings)
    assert parent_before=={str(p):file_sha256(p) for p in parent_dir.rglob('*') if p.is_file()}


def test_cli_writes_fixed_mode_run_manifest(tmp_path):
    free, fixed = registries()
    prepared, window, _ = fixture(free, tmp_path/'sources')
    spec=importlib.util.spec_from_file_location('fixed_m5_main',ROOT/'scripts/run_m5_joint_dynamic_wslsHist_action_hist_sliding_window.py')
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    argv=['--raw-data-root',str(tmp_path/'raw'), '--registry',str(FIXED_CONFIG),
          '--source-results-dir',str(tmp_path/'sources'),'--output-dir',str(tmp_path/'outputs'),
          '--window-limit','1','--maximum-cycles','1','--weight-steps','2',
          '--sensory-steps','1','--action-steps','1','--wsls-steps','1','--dynamic-steps','1']
    with patch.object(runner,'prepare_full_session_matched_data',return_value=prepared):
        assert runner.main(argv)==0
    root=tmp_path/'outputs'/FIXED_KAPPA_MODEL_ID/'MC08/full_session_matched_v1'
    manifests=list(root.glob('run_manifest_windows_*.json'))
    assert len(manifests)==1
    record=json.loads(manifests[0].read_text())
    assert record['model_id']==FIXED_KAPPA_MODEL_ID and record['kappa_mode']=='fixed_one'
    assert record['number_of_free_parameters']==11 and 'kappa' not in record['free_parameter_order']
    assert not (tmp_path/'outputs'/MODEL_ID).exists()
