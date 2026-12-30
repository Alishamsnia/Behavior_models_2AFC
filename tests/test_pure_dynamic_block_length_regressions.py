"""Regression coverage for duration tails, boundary grids, and fit resume."""

from argparse import Namespace
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch

from m0_sensory_v1.model.fit import LBFGSSettings
from m0_sensory_v1.model.m1_session import M1SessionTrials
from pure_dynamic_block_length_v1.analysis import build_pure_dynamic_block_length_hazard_curve
from pure_dynamic_block_length_v1.diagnostics import (
    _duration_statistics,
    build_pure_dynamic_block_length_implied_duration_distribution,
    summarize_pure_dynamic_block_length_hazard_duration,
)
from pure_dynamic_block_length_v1.fit import fit_pure_dynamic_block_length_single_initialization
from pure_dynamic_block_length_v1.identifiability import (
    evaluate_pure_dynamic_block_length_dynamic_surface,
    profile_pure_dynamic_block_length_dynamic_surface,
)
from pure_dynamic_block_length_v1.registry import load_pure_dynamic_block_length_model_registry


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def registry():
    return load_pure_dynamic_block_length_model_registry()


@pytest.fixture
def session():
    return M1SessionTrials(
        mouse_id="mouse", session_id="session", split_role="train",
        duration_s=torch.ones(8, dtype=torch.float64),
        choice_long=torch.tensor([0., 1.] * 4, dtype=torch.float64),
        category_long=torch.tensor([0., 0., 1., 1.] * 2, dtype=torch.float64),
        feedback_valid=torch.ones(8, dtype=torch.bool),
    )


@pytest.mark.parametrize("hazard", [1e-18, 0.04, 0.5, 1.0])
def test_duration_statistics_match_geometric_law(hazard):
    mean, *rest = _duration_statistics(np.full(65, hazard))
    assert mean == pytest.approx(1 / hazard, rel=2e-14)
    for quantile, probability in zip(rest[:-1], (.10, .25, .50, .75, .90, .95)):
        expected = 1 if hazard == 1 else int(np.ceil(np.log1p(-probability) / np.log1p(-hazard)))
        # Above 2**53, float64 cannot resolve individual trial counts.
        if expected > 2**53:
            assert quantile == pytest.approx(expected, rel=2e-15)
        else:
            assert quantile == expected
    expected_tail = 0 if hazard == 1 else float(np.exp(64 * np.log1p(-hazard)))
    assert rest[-1] == pytest.approx(expected_tail)


@pytest.mark.parametrize("state", ["biased", "neutral"])
def test_tiny_hazard_table_is_bounded_and_summary_keeps_full_tail(registry, state):
    raw = torch.tensor([-3., -3., -40., 1., -50.], dtype=torch.float64)
    with np.errstate(all="raise"):
        table = build_pure_dynamic_block_length_implied_duration_distribution(
            raw, registry, block_state=state, maximum_duration=65,
        )
        summary = summarize_pure_dynamic_block_length_hazard_duration(raw, registry)
    assert len(table) == 65
    assert table.attrs["table_truncated"]
    assert table.probability.sum() + table.attrs["unallocated_tail_probability"] == pytest.approx(1.)
    assert table.remaining_probability_after_duration.iloc[-1] == table.attrs["unallocated_tail_probability"]
    hazards = build_pure_dynamic_block_length_hazard_curve(raw, registry)[f"{state}_hazard"].to_numpy()
    prefix_survival = np.concatenate(([1.], np.exp(np.cumsum(np.log1p(-hazards[:-1])))))
    expected_mean = prefix_survival[:-1].sum() + prefix_survival[-1] / hazards[-1]
    name = "" if state == "biased" else "neutral_"
    assert getattr(summary, f"{name}implied_mean_duration") == pytest.approx(expected_mean)
    assert getattr(summary, f"{name}implied_duration_median") > 10**15
    json.dumps(summary.as_dict(), allow_nan=False)


@pytest.mark.parametrize("state", ["biased", "neutral"])
def test_analytical_summary_matches_enumerated_normal_hazard(registry, state):
    raw = registry.initializations[0].raw_tensor()
    table = build_pure_dynamic_block_length_implied_duration_distribution(raw, registry, block_state=state)
    assert not table.attrs["table_truncated"]
    assert len(table) <= 5000
    summary = summarize_pure_dynamic_block_length_hazard_duration(raw, registry)
    prefix = "" if state == "biased" else "neutral_"
    assert getattr(summary, f"{prefix}implied_mean_duration") == pytest.approx(
        np.dot(table.duration_trials, table.probability), abs=1e-8,
    )
    for label, probability in (("q10", .1), ("q25", .25), ("median", .5), ("q75", .75), ("q90", .9), ("q95", .95)):
        expected = int(table.loc[table.cumulative_probability >= probability, "duration_trials"].iloc[0])
        assert getattr(summary, f"{prefix}implied_duration_{label}") == expected


def test_zero_hazard_is_reported_without_crash_or_invalid_json(registry):
    raw = torch.tensor([-3., -3., -1000., 1., -50.], dtype=torch.float64)
    table = build_pure_dynamic_block_length_implied_duration_distribution(raw, registry, maximum_duration=65)
    assert len(table) == 65
    assert table.attrs["unallocated_tail_probability"] == 1
    exported = summarize_pure_dynamic_block_length_hazard_duration(raw, registry).as_dict()
    assert exported["implied_mean_duration"] is None
    assert exported["implied_duration_median"] is None
    assert "implied_mean_duration" in exported["nonfinite_duration_statistics"]
    json.dumps(exported, allow_nan=False)


def test_tiny_tail_probability_is_not_replaced_by_early_stopping_residual():
    statistics = _duration_statistics(np.full(65, .9))
    assert statistics[-1] == pytest.approx(float(np.exp(64 * np.log1p(-.9))), abs=0, rel=1e-12)


def test_duration_csv_and_manifest_preserve_truncated_tail(registry, tmp_path):
    from pure_dynamic_block_length_sliding_window_v1 import analysis

    raw = torch.tensor([-3., -3., -40., 1., -50.], dtype=torch.float64)
    with ExitStack() as stack:
        for name, value in (("figure_ready", None), ("_prediction_figures", {}),
                            ("plot_parameter_history", []), ("plot_nll_history", []),
                            ("summarize_pure_dynamic_block_length_prediction_diagnostics", pd.DataFrame()),
                            ("generate_pure_dynamic_block_length_diagnostic_figures", {}),
                            ("generate_pure_dynamic_block_length_duration_figures", ())):
            if name == "figure_ready":
                stack.enter_context(patch.object(analysis, name, side_effect=lambda data: data))
            else:
                stack.enter_context(patch.object(analysis, name, return_value=value))
        manifest = analysis.generate_pure_dynamic_block_length_experiment_outputs(
            pd.DataFrame(), {"model_id": registry.model_id, "runs": []}, raw, registry,
            tmp_path / "plots", tmp_path / "diagnostics", include_full_run_length_distributions=False,
        )
    metadata = manifest["native_diagnostics"]["duration_distribution_metadata"]
    for state in ("biased", "neutral"):
        assert metadata[state]["table_truncated"]
        exported = pd.read_csv(tmp_path / "diagnostics" / f"implied_duration_distribution_{state}.csv")
        assert len(exported) == 5000
        assert exported.remaining_probability_after_duration.iloc[-1] == pytest.approx(metadata[state]["unallocated_tail_probability"])
    json.dumps(manifest, allow_nan=False)


def test_successful_low_hazard_fit_has_working_default_diagnostics(registry, session, runner):
    initialization = replace(registry.initializations[0], ah=-40., bh=1e-8)
    custom = replace(registry, initializations=(initialization,))
    result = fit_pure_dynamic_block_length_single_initialization(
        [session], [replace(session, split_role="validation")], custom, initialization,
        optimizer_strategy="lbfgs", lbfgs_settings=LBFGSSettings(maximum_steps=25),
    )
    assert result.converged and result.tail_occupancy_acceptable
    table = build_pure_dynamic_block_length_implied_duration_distribution(result.best_raw_parameters, custom)
    assert len(table) == 5000
    assert table.attrs["table_truncated"]
    assert np.isfinite(summarize_pure_dynamic_block_length_hazard_duration(result.best_raw_parameters, custom).implied_mean_duration)
    requested = options()
    requested.lbfgs_max_steps = 25
    assert not runner._optimizer_settings_are_stale(result.as_dict(), requested, custom)
    requested.lbfgs_max_steps = 26
    assert runner._optimizer_settings_are_stale(result.as_dict(), requested, custom)


@pytest.mark.parametrize("pair", [("ah", "bh"), ("ah", "delta0"), ("delta0", "bh")])
def test_boundary_grid_preserves_untouched_raw_coordinates(registry, session, pair):
    from pure_dynamic_block_length_v1 import identifiability

    raw = torch.tensor([50., -1000., -2., -1000., -1000.], dtype=torch.float64)
    seen = []
    real_objective = identifiability._objective

    def observe(records, candidate, active_registry, role):
        seen.append(candidate.clone())
        return real_objective(records, candidate, active_registry, role)

    with patch.object(identifiability, "_objective", side_effect=observe):
        table = evaluate_pure_dynamic_block_length_dynamic_surface([session], raw, registry, pair=pair, grid_points=3)
    assert len(table) == 9
    assert np.isfinite(table.mean_nll).all()
    unchanged = [i for i, name in enumerate(registry.parameter_order) if name not in pair]
    for candidate in seen:
        torch.testing.assert_close(candidate[unchanged], raw[unchanged], rtol=0, atol=0)


def test_profiled_grid_accepts_saturated_lapses(registry, session):
    raw = torch.tensor([50., -1000., -2., 1., -3.], dtype=torch.float64)
    surface = profile_pure_dynamic_block_length_dynamic_surface(
        [session], raw, registry, grid_points=3, maximum_lbfgs_steps=2,
    )
    assert len(surface) == 9
    assert np.isfinite(surface.mean_nll).all()
    np.testing.assert_allclose(surface.profiled_ah, surface.ah, atol=1e-14)
    np.testing.assert_allclose(surface.profiled_bh, surface.bh, atol=1e-14)


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location(
        "pure_dynamic_regression_runner", ROOT / "scripts/run_pure_dynamic_block_length_sliding_window.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def options(strategy="lbfgs"):
    return Namespace(
        optimizer=strategy, max_epochs=None, learning_rate=None, adam_warmup_epochs=1000,
        lbfgs_max_steps=250, lbfgs_learning_rate=1., lbfgs_history_size=10,
        lbfgs_max_evaluations=20, lbfgs_tolerance_grad=1e-9, lbfgs_tolerance_change=1e-12,
        workflow="full_session_matched", include_full_run_length_distributions=False,
        identifiability_grid_points=0, truncation_sensitivity=False, resume=True,
        rolling_workers=8, rolling_threads_per_worker=1,
    )


def saved_run(registry, strategy="lbfgs"):
    return {
        "optimizer_strategy": strategy,
        "optimizer_settings": {
            "strategy": strategy, "backend": "torch", "full_batch": True,
            "adam": {
                "maximum_epochs": 1000 if strategy == "hybrid" else registry.optimizer.maximum_epochs if strategy == "adam" else 0,
                "initial_learning_rate": registry.optimizer.initial_learning_rate,
                "scheduler": "registered_reduce_on_plateau",
            },
            "lbfgs": LBFGSSettings().as_dict(),
        },
    }


@pytest.mark.parametrize("strategy", ["adam", "lbfgs", "hybrid"])
def test_resume_compares_every_active_optimizer_control(runner, registry, strategy):
    original = options(strategy)
    record = saved_run(registry, strategy)
    assert not runner._optimizer_settings_are_stale(record, original, registry)
    changes = {"optimizer": "adam" if strategy != "adam" else "lbfgs"}
    if strategy in {"adam", "hybrid"}:
        changes["learning_rate"] = .123
        changes["max_epochs" if strategy == "adam" else "adam_warmup_epochs"] = 3000
    if strategy in {"lbfgs", "hybrid"}:
        changes.update(lbfgs_max_steps=1000, lbfgs_learning_rate=.5, lbfgs_history_size=5,
                       lbfgs_max_evaluations=40, lbfgs_tolerance_grad=1e-7, lbfgs_tolerance_change=1e-10)
    for name, value in changes.items():
        changed = deepcopy(original)
        setattr(changed, name, value)
        assert runner._optimizer_settings_are_stale(record, changed, registry), name
    mixed = {"runs": [deepcopy(record), deepcopy(record)]}
    mixed["runs"][1]["optimizer_settings"]["strategy"] = "other"
    assert runner._optimizer_settings_are_stale(mixed, original, registry)
    assert runner._optimizer_settings_are_stale({}, original, registry)


def test_resume_compares_effective_defaults_and_ignores_inactive_controls(runner, registry):
    requested = options("adam")
    requested.max_epochs = registry.optimizer.maximum_epochs
    requested.learning_rate = registry.optimizer.initial_learning_rate
    requested.lbfgs_max_steps = 9999
    requested.rolling_workers = 1
    assert not runner._optimizer_settings_are_stale(saved_run(registry, "adam"), requested, registry)


@pytest.mark.parametrize("status", ["complete", "no_winner"])
def test_changed_rolling_budget_refits_even_when_outputs_exist(runner, registry, tmp_path, status):
    args = options()
    args.lbfgs_max_steps = 1000
    window = SimpleNamespace(window_id=1, directory_name="window_001", training_session_ids=("s",),
                             validation_session_ids=("v",), training_ranks=(1,), validation_ranks=(2,), test_rank=3)
    output = tmp_path / window.directory_name
    output.mkdir()
    (output / "fit_result.json").write_text(json.dumps({"runs": [saved_run(registry)]}))
    (output / "window_manifest.json").write_text(json.dumps({"status": status, "full_run_length_distributions_included": False}))
    with ExitStack() as stack:
        for name, value in (("figure_outputs_are_current", True), ("_optional_outputs_current", True),
                            ("result_registry_is_stale", False), ("manifest_fingerprint_is_stale", False)):
            stack.enter_context(patch.object(runner, name, return_value=value))
        stack.enter_context(patch.object(runner, "_sessions", return_value=()))
        fitting = stack.enter_context(patch.object(runner, "fit_pure_dynamic_block_length_all_initializations", side_effect=RuntimeError("refit reached")))
        with pytest.raises(RuntimeError, match="refit reached"):
            runner._fit_window(None, window, registry, args, tmp_path)
        assert fitting.call_args.kwargs["lbfgs_settings"].maximum_steps == 1000


@pytest.mark.parametrize("status", ["complete", "ineligible"])
@pytest.mark.parametrize("change", ["budget", "initialization"])
def test_single_session_refits_changed_budget_or_initialization(runner, registry, tmp_path, status, change):
    row = {f"initial_{name}": float(value) for name, value in zip(registry.parameter_order, registry.initializations[0].constrained_tensor())}
    record = saved_run(registry)
    record["initial_constrained_parameters"] = [row[f"initial_{name}"] for name in registry.parameter_order]
    args = vars(options()).copy()
    args["lbfgs"] = LBFGSSettings(maximum_steps=1000 if change == "budget" else 250).as_dict()
    if change == "initialization":
        row["initial_delta0"] += .2
    (tmp_path / "fine_tune_fit_result.json").write_text(json.dumps(record))
    (tmp_path / "single_session_manifest.json").write_text(json.dumps({"status": status, "full_run_length_distributions_included": False}))
    payload = dict(registry=registry, output=str(tmp_path), optimizer_args=args, initialization=row,
                   resume=True, threads_per_worker=1, session_id="s", prefix=pd.DataFrame(), heldout=pd.DataFrame())
    with ExitStack() as stack:
        for name, value in (("figure_outputs_are_current", True), ("_optional_outputs_current", True),
                            ("result_registry_is_stale", False), ("manifest_fingerprint_is_stale", False)):
            stack.enter_context(patch.object(runner, name, return_value=value))
        stack.enter_context(patch.object(runner, "pure_dynamic_block_length_session_trials_from_frame", return_value=None))
        fitting = stack.enter_context(patch.object(runner, "fit_pure_dynamic_block_length_single_initialization", side_effect=RuntimeError("refit reached")))
        with pytest.raises(RuntimeError, match="refit reached"):
            runner._single_session_job(payload)
        assert fitting.called
