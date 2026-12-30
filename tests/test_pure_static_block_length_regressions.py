"""Boundary diagnostics and rolling-result reuse for the pure static model."""

from argparse import Namespace
from dataclasses import replace
from decimal import Decimal, localcontext
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch

from m0_sensory_v1.model.fit import LBFGSSettings
from m0_sensory_v1.model.m1_session import M1SessionTrials
from pure_static_block_length_sliding_window_v1.experiment import (
    aggregate_pure_static_block_length_session_initializations,
)
from pure_static_block_length_v1.analysis import (
    build_pure_static_block_length_trial_predictions,
    fitted_parameter_summary,
    save_pure_static_block_length_analysis_outputs,
)
from pure_static_block_length_v1.diagnostics import geometric_mean_duration
from pure_static_block_length_v1.fit import fit_pure_static_block_length_single_initialization
from pure_static_block_length_v1.parameters import decode_pure_static_block_length_raw_parameters
from pure_static_block_length_v1.registry import load_pure_static_block_length_model_registry
from pure_static_block_length_v1.session import evaluate_pure_static_block_length_session


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def registry():
    return load_pure_static_block_length_model_registry()


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location(
        "pure_static_regression_runner", ROOT / "scripts/run_pure_static_block_length_sliding_window.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def session(n=8):
    return M1SessionTrials(
        mouse_id="mouse", session_id="session", split_role="train",
        duration_s=torch.ones(n, dtype=torch.float64),
        choice_long=torch.tensor([0., 1.] * (n // 2), dtype=torch.float64),
        category_long=torch.tensor([0., 1.] * (n // 2), dtype=torch.float64),
        feedback_valid=torch.ones(n, dtype=torch.bool),
    )


def frame(record):
    return pd.DataFrame({
        "mouse_id": record.mouse_id, "session_id": record.session_id,
        "trial_index": np.arange(record.choice_long.numel()),
        "duration_s": record.duration_s.numpy(), "choice_long": record.choice_long.numpy(),
        "category_long": record.category_long.numpy(), "feedback_valid": record.feedback_valid.numpy(),
        "true_block": "N", "split_role": record.split_role,
    })


@pytest.mark.parametrize("hazard,scale,expected", [
    (0., 1., None), (1e-320, 1., None), (1e-308, 1., 1e308),
    (1e-308, 2., None), (.05, 1., 20.), (.05, 2., 40.), (1., 1., 1.),
])
def test_geometric_duration_handles_zero_and_reciprocal_overflow(hazard, scale, expected):
    actual = geometric_mean_duration(hazard, scale=scale)
    if expected is None:
        assert actual is None
    else:
        assert actual == pytest.approx(expected)


@pytest.mark.parametrize("ah", [-1000., -40., 0., 50., 1000.])
def test_summary_and_predictions_preserve_boundary_parameters(registry, ah):
    raw = torch.tensor([-3., -3., ah, 1000.], dtype=torch.float64)
    parameters = decode_pure_static_block_length_raw_parameters(raw)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        summary = fitted_parameter_summary(parameters.as_tensor().tolist())
        predictions = build_pure_static_block_length_trial_predictions(frame(session()), raw, registry)
    assert summary["hazard"] == float(parameters.hazard)
    assert summary["theta_S"] == float(parameters.prototypes()[1])
    assert summary["theta_L"] == float(parameters.prototypes()[2])
    assert (predictions.fitted_ah == ah).all()
    assert np.isfinite(predictions.model_probability_long).all()
    if ah == -1000.:
        assert summary["biased_mean_block_duration_trials"] is None
        assert summary["neutral_mean_block_duration_trials"] is None
        assert predictions.fitted_biased_mean_block_duration_trials.isna().all()
    else:
        assert summary["biased_mean_block_duration_trials"] == pytest.approx(1 / float(parameters.hazard))
    json.dumps(summary, allow_nan=False)


def test_zero_hazard_fit_and_exports_complete_without_changing_eligibility(registry, tmp_path):
    initial = replace(registry.initializations[0], ah=-1000.)
    custom = replace(registry, initializations=(initial,))
    record = session()
    result = fit_pure_static_block_length_single_initialization(
        [record], [replace(record, split_role="validation")], custom, initial,
        optimizer_strategy="lbfgs", lbfgs_settings=LBFGSSettings(maximum_steps=25),
    )
    assert result.converged
    assert all(value for _, value in result.convergence_checks)
    assert result.boundary_proximity.hazard_from_zero == 0.
    assert result.boundary_proximity.subjective_mean_block_duration_trials is None
    json.dumps(result.as_dict(), allow_nan=False)
    predictions = build_pure_static_block_length_trial_predictions(frame(record), result.best_raw_parameters, custom)
    summary = {"model_id": custom.model_id, "mouse_id": record.mouse_id,
               "winner_start_id": initial.start_id, "runs": [result.as_dict()]}
    exported = save_pure_static_block_length_analysis_outputs(predictions, summary, tmp_path, test_unlocked=False)
    assert exported["fitted_parameters"]["biased_mean_block_duration_trials"] is None
    assert json.loads((tmp_path / "model_output_summary.json").read_text()) == exported
    assert pd.read_csv(tmp_path / "trial_predictions.csv").fitted_biased_mean_block_duration_trials.isna().all()


@pytest.mark.parametrize("ah,delta0", [(-1000., 1.), (50., 1.), (1000., 1.), (-2., 50.), (-2., 1000.)])
def test_single_contributor_aggregation_retains_saturated_logit(ah, delta0):
    assignments = pd.DataFrame({"mouse_id": ["m", "m"], "session_id": ["s", "fallback"], "chronological_rank": [1, 2]})
    windows = [SimpleNamespace(window_id=1, training_session_ids=("s",))]
    table = aggregate_pure_static_block_length_session_initializations(assignments, windows, {1: [.03, .05, ah, delta0]})
    np.testing.assert_allclose(table.initial_ah, ah, rtol=0, atol=1e-12)
    np.testing.assert_allclose(table.initial_delta0, delta0, rtol=0, atol=1e-12)
    assert np.isfinite(table.initial_ah).all()
    assert np.isfinite(table.initial_delta0).all()


def test_multiple_saturated_contributors_still_average_on_probability_scale():
    assignments = pd.DataFrame({"mouse_id": ["m"], "session_id": ["s"], "chronological_rank": [1]})
    windows = [SimpleNamespace(window_id=i, training_session_ids=("s",)) for i in (1, 2)]
    table = aggregate_pure_static_block_length_session_initializations(
        assignments, windows, {1: [.03, .05, 50., 50.], 2: [.03, .05, 80., 80.]},
    )
    with localcontext() as ctx:
        ctx.prec = 120
        probabilities = [1 / (1 + (-Decimal(x)).exp()) for x in (50, 80)]
        mean = sum(probabilities) / 2
        expected = float((mean / (1 - mean)).ln())
    assert table.initial_ah.iloc[0] == pytest.approx(expected, abs=1e-12)
    assert table.initial_delta0.iloc[0] == pytest.approx(expected, abs=1e-12)
    assert table.initial_ah.iloc[0] != pytest.approx(65.)  # Averaging logits would change the rule.


@pytest.fixture
def saved_window(tmp_path, monkeypatch, registry, runner):
    sources = tmp_path / "src"
    sources.mkdir()
    source = sources / "model.py"
    source.write_text("original model source\n")
    monkeypatch.setattr(runner, "SOURCE_ROOT", sources)
    from _resume_staleness import source_code_sha256

    summary = {"winner_start_id": None, "runs": [{
        "registry_config_sha256": sha256(registry.config_path.read_bytes()).hexdigest(),
        "optimizer_strategy": "lbfgs",
        "optimizer_settings": {"strategy": "lbfgs", "backend": "torch", "full_batch": True,
                               "lbfgs": LBFGSSettings().as_dict()},
    }]}
    path = tmp_path / "fit_result.json"
    path.write_text(json.dumps(summary))
    manifest = {"status": "no_winner", "resume_fingerprint": {"source_code_sha256": source_code_sha256(sources)}}
    manifest_path = tmp_path / "window_manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    args = Namespace(optimizer="lbfgs", lbfgs_max_steps=250, lbfgs_learning_rate=1., lbfgs_history_size=10,
                     lbfgs_max_evaluations=20, lbfgs_tolerance_grad=1e-9, lbfgs_tolerance_change=1e-12)
    return path, summary, manifest_path, source, args


def test_single_only_accepts_unchanged_result_including_no_winner(saved_window, registry, runner):
    path, summary, _, _, args = saved_window
    assert runner._load_window_for_single_only(path, registry, args) == summary


def test_single_only_rejects_changed_registry(saved_window, registry, runner):
    path, summary, _, _, args = saved_window
    summary["runs"][0]["registry_config_sha256"] = "old registry"
    path.write_text(json.dumps(summary))
    with pytest.raises(RuntimeError, match="registry or source has changed"):
        runner._load_window_for_single_only(path, registry, args)


def test_single_only_rejects_changed_recorded_source(saved_window, registry, runner):
    path, _, _, source, args = saved_window
    source.write_text("updated model source\n")
    with pytest.raises(RuntimeError, match="registry or source has changed"):
        runner._load_window_for_single_only(path, registry, args)


def test_single_only_still_rejects_changed_optimizer(saved_window, registry, runner):
    path, _, _, _, args = saved_window
    args.lbfgs_max_steps = 1000
    with pytest.raises(RuntimeError, match="optimizer settings"):
        runner._load_window_for_single_only(path, registry, args)


def test_single_only_keeps_shared_legacy_fingerprint_policy(saved_window, registry, runner):
    path, summary, manifest_path, source, args = saved_window
    manifest_path.write_text(json.dumps({"status": "complete"}))
    source.write_text("unverifiable historical source\n")
    assert runner._load_window_for_single_only(path, registry, args) == summary


@pytest.mark.parametrize("change", ["registry", "source"])
def test_single_only_cli_rejects_stale_results_before_figures_or_fine_tuning(
    saved_window, registry, runner, tmp_path, monkeypatch, change,
):
    _, summary, manifest_path, source, args = saved_window
    args.workflow = runner.FULL_SESSION_MATCHED_WORKFLOW
    args.registry = registry.config_path
    args.raw_data_root = tmp_path
    args.sliding_output_dir = tmp_path / "sliding"
    args.single_output_dir = tmp_path / "single"
    args.identifiability_grid_points = 0
    args.rolling_workers = args.rolling_threads_per_worker = args.window_parallel_workers = 1
    args.single_session_workers = args.single_session_threads_per_worker = 1
    args.window_limit = None
    args.single_only, args.sliding_only = True, False
    prepared = SimpleNamespace(
        mouse_id="mouse", assignments=pd.DataFrame({"session_id": ["session"]}),
        source_files=(), source_sha256=(), full_session_block_audit=lambda: pd.DataFrame(),
    )
    window = SimpleNamespace(window_id=1, directory_name="window_001")
    output = args.sliding_output_dir / registry.model_id / "mouse" / "full_session_matched_v1" / window.directory_name
    output.mkdir(parents=True)
    if change == "registry":
        summary["runs"][0]["registry_config_sha256"] = "old registry"
    else:
        source.write_text("updated model source\n")
    (output / "fit_result.json").write_text(json.dumps(summary))
    (output / "window_manifest.json").write_text(manifest_path.read_text())
    monkeypatch.setattr(runner, "_parse_args", lambda: args)
    monkeypatch.setattr(runner, "load_pure_static_block_length_model_registry", lambda path: registry)
    monkeypatch.setattr(runner, "prepare_sliding_data", lambda *unused: prepared)
    monkeypatch.setattr(runner, "build_sliding_windows", lambda assignments: [window])
    figures, fine_tuning = Mock(), Mock()
    monkeypatch.setattr(runner, "_generate_sliding_global_figures", figures)
    monkeypatch.setattr(runner, "_fine_tune_all", fine_tuning)
    with pytest.raises(RuntimeError, match="registry or source has changed"):
        runner.main()
    figures.assert_not_called()
    fine_tuning.assert_not_called()


def test_high_hazard_can_predict_alternation():
    record = session(n=80)
    raw = torch.tensor([-3., -3., float(torch.logit(torch.tensor(.9))), 5.], dtype=torch.float64)
    predictions = evaluate_pure_static_block_length_session(record, decode_pure_static_block_length_raw_parameters(raw)).predictions
    previous_category = record.category_long[-11:-1]
    next_prior = predictions.prior_long[-10:]
    assert bool((next_prior[previous_category == 0] > .8).all())
    assert bool((next_prior[previous_category == 1] < .2).all())
