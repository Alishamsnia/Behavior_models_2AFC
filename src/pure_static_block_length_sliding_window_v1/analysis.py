"""Experiment-only figures and pooled exports for Pure_static_block_length
sliding-window fits. Mirrors ``pure_dynamic_block_length_sliding_window_v1``
with the run-length, duration, and tail outputs removed (this model has a
constant hazard and no run-length state)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Iterable

import pandas as pd
import torch

from m0_sensory_v1.analysis import _plot_event_grid, plot_nll_history, plot_parameter_history
from m0_sliding_window_v1.analysis import (
    figure_ready,
    plot_adaptive_psychometrics,
    pool_prediction_tables,
)
from pure_static_block_length_v1.analysis import fitted_parameter_summary
from pure_static_block_length_v1.figures import (
    generate_pure_static_block_length_diagnostic_figures,
    generate_pure_static_block_length_identifiability_figure,
)
from pure_static_block_length_v1.identifiability import evaluate_pure_static_block_length_hazard_contrast_surface

from .experiment import PURE_STATIC_BLOCK_LENGTH_PARAMETER_NAMES


FIGURE_ANALYSIS_SCHEMA_VERSION = "pure_static_block_length_sliding_experiment_analysis_v1"
GLOBAL_ANALYSIS_SCHEMA_VERSION = "pure_static_block_length_sliding_global_analysis_v1"


def _atomic_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _prediction_figures(predictions: pd.DataFrame, output: Path) -> dict[str, list[str]]:
    files: dict[str, list[str]] = {}
    files["psychometrics"] = plot_adaptive_psychometrics(predictions, output, model_label="Pure_static")
    files["rare_trials"] = _plot_event_grid(
        predictions, output,
        events=(("rare_long_in_short", "Rare long in short block"),
                ("rare_short_in_long", "Rare short in long block")),
        window=3, stem="rare_trial_performance",
        title="Pure_static_block_length performance around rare trials (±3 retained decisions)",
        model_label="Pure_static",
    )
    files["block_transitions"] = _plot_event_grid(
        predictions, output,
        events=(("short_to_long", "Short → long"), ("long_to_short", "Long → short")),
        window=10, stem="block_transition_performance",
        title="Pure_static_block_length performance around block transitions (±10 retained decisions)",
        model_label="Pure_static",
    )
    return files


def _normalized_fit_summary(fit_summary: dict) -> dict:
    normalized = copy.deepcopy(fit_summary)
    for run in normalized.get("runs", []):
        for row in run.get("history", []):
            row.setdefault("epoch", row.get("step"))
            row.setdefault("constrained_parameters_after_step", row.get("constrained_parameters"))
    return normalized


def generate_pure_static_block_length_experiment_outputs(
    predictions: pd.DataFrame,
    fit_summary: dict,
    best_constrained_parameters,
    m0_style_output_directory: str | Path,
    diagnostic_output_directory: str | Path,
) -> dict:
    """Generate adaptive behavioral, optimization, and native Pure_static_block_length outputs."""

    if fit_summary.get("model_id") != "Pure_static_block_length_v1":
        raise ValueError("Pure_static_block_length experiment outputs require a matching fit summary")
    output = Path(m0_style_output_directory).expanduser().resolve()
    diagnostics = Path(diagnostic_output_directory).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    diagnostics.mkdir(parents=True, exist_ok=True)
    ready = figure_ready(predictions)
    files = _prediction_figures(ready, output)
    normalized = _normalized_fit_summary(fit_summary)
    files["parameters"] = plot_parameter_history(
        normalized, output, parameter_names=PURE_STATIC_BLOCK_LENGTH_PARAMETER_NAMES, model_label="Pure_static",
    )
    files["nll"] = plot_nll_history(normalized, output)
    fitted = fitted_parameter_summary(best_constrained_parameters)
    _atomic_json(fitted, diagnostics / "fitted_hazard_and_prototypes.json")
    native_manifest = generate_pure_static_block_length_diagnostic_figures(ready, diagnostics)
    manifest = {
        "analysis_schema_version": FIGURE_ANALYSIS_SCHEMA_VERSION,
        "model_id": fit_summary.get("model_id"),
        "mouse_id": fit_summary.get("mouse_id"),
        "winner_start_id": fit_summary.get("winner_start_id"),
        "test_unlocked": True,
        "psychometric_binning": (
            "up to four quantile bins separately for short and long trials; "
            "sparse panels use fewer bins; deterministic N(0,1e-6) jitter, "
            "seed 42; session-balanced; no logistic fit"
        ),
        "hazard_parameterization": "constant h_B=sigmoid(ah); h_N=h_B/2; implied mean block duration 1/h_B",
        "prototype_policy": "static fitted (delta0), no learning",
        "fitted_hazard_and_prototypes": fitted,
        "files": files,
        "native_diagnostics": {
            "directory": str(diagnostics),
            "manifest": native_manifest,
        },
    }
    _atomic_json(manifest, output / "pure_static_block_length_sliding_figure_manifest.json")
    return manifest


def generate_identifiability_outputs(
    sessions, best_raw_parameters, registry, output_directory: str | Path, *, grid_points: int
) -> dict:
    """Generate the registered fixed-other-two ``(ah,delta0)`` surface (M2_hmm_static's own grid)."""

    if grid_points < 3:
        raise ValueError("Pure_static_block_length identifiability grids require at least three points")
    output = Path(output_directory).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    surface = evaluate_pure_static_block_length_hazard_contrast_surface(
        sessions, torch.as_tensor(best_raw_parameters, dtype=torch.float64), registry, grid_points=grid_points,
    )
    manifest = generate_pure_static_block_length_identifiability_figure(surface, output)
    manifest.update({
        "grid_points_per_axis": grid_points,
        "surface_count": 1,
        "total_grid_evaluations": grid_points * grid_points,
        "profiled": False,
    })
    _atomic_json(manifest, output / "pure_static_block_length_identifiability_manifest.json")
    return manifest


def figure_outputs_are_current(output_directory: str | Path) -> bool:
    path = Path(output_directory) / "pure_static_block_length_sliding_figure_manifest.json"
    if not path.is_file():
        return False
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return manifest.get("analysis_schema_version") == FIGURE_ANALYSIS_SCHEMA_VERSION


def identifiability_outputs_are_current(output_directory: str | Path, *, grid_points: int) -> bool:
    if grid_points == 0:
        return True
    path = Path(output_directory) / "pure_static_block_length_identifiability_manifest.json"
    if not path.is_file():
        return False
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return manifest.get("grid_points_per_axis") == grid_points and manifest.get("surface_count") == 1


def generate_global_prediction_figures(
    sources: Iterable[tuple[str, str | Path]], output_directory: str | Path, *, source_kind: str
) -> dict:
    """Pool all Pure_static_block_length prediction instances and regenerate behavioral figures."""

    source_list = list(sources)
    pooled = pool_prediction_tables(source_list)
    output = Path(output_directory).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    pooled.to_csv(output / "pooled_trial_predictions.csv", index=False)
    analysis = figure_ready(pooled)
    analysis["session_id"] = analysis["analysis_session_id"]
    files = _prediction_figures(analysis, output)
    manifest = {
        "analysis_schema_version": GLOBAL_ANALYSIS_SCHEMA_VERSION,
        "model_id": "Pure_static_block_length_v1",
        "source_kind": source_kind,
        "source_count": len(source_list),
        "source_run_ids": [source_id for source_id, _ in source_list],
        "split_trial_counts": {
            role: int(pooled["split_role"].eq(role).sum()) for role in ("train", "validation", "test")
        },
        "split_prediction_unit_counts": {
            role: int(pooled.loc[pooled["split_role"].eq(role), "analysis_session_id"].nunique())
            for role in ("train", "validation", "test")
        },
        "pooling_policy": (
            "all predictions retained within each split; repeated physical sessions "
            "from different rolling windows are distinct window-session analysis units"
        ),
        "files": {"pooled_predictions": ["pooled_trial_predictions.csv"], **files},
    }
    _atomic_json(manifest, output / "global_figure_manifest.json")
    return manifest


__all__ = [
    "FIGURE_ANALYSIS_SCHEMA_VERSION", "figure_outputs_are_current", "figure_ready",
    "generate_global_prediction_figures", "generate_identifiability_outputs",
    "generate_pure_static_block_length_experiment_outputs", "identifiability_outputs_are_current",
]
