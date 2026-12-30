"""Auditable trial-level exports for Pure_static_block_length_v1.

Column names follow M2_hmm_static_v1's own exports
(``m0_sensory_v1.m2_analysis.build_m2_trial_predictions``) for every
quantity this model shares with it; the sensory columns (decision
boundaries, decision regime, sensory SD) do not exist here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch

from .parameters import PURE_STATIC_BLOCK_LENGTH_PARAMETER_ORDER, decode_pure_static_block_length_raw_parameters
from .diagnostics import geometric_mean_duration
from .session import evaluate_pure_static_block_length_session, pure_static_block_length_session_trials_from_frame


PURE_STATIC_BLOCK_LENGTH_PARAMETER_NAMES = PURE_STATIC_BLOCK_LENGTH_PARAMETER_ORDER


def build_pure_static_block_length_trial_predictions(
    canonical_trials: pd.DataFrame,
    raw_parameters: Iterable[float],
    registry,
    *,
    allow_test: bool = False,
) -> pd.DataFrame:
    """Rebuild Pure_static_block_length independently per session and export its causal trajectory."""

    required = {
        "mouse_id", "session_id", "trial_index", "duration_s", "choice_long",
        "category_long", "feedback_valid", "true_block", "split_role",
    }
    if missing := sorted(required.difference(canonical_trials.columns)):
        raise KeyError(f"Canonical Pure_static_block_length table is missing columns: {missing}")
    roles = set(canonical_trials["split_role"].astype(str))
    if "test" in roles and not allow_test:
        raise PermissionError("Pure_static_block_length test predictions require allow_test=True")
    if unknown := roles.difference({"train", "validation", "test"}):
        raise ValueError(f"Unknown Pure_static_block_length split roles: {sorted(unknown)}")
    raw = torch.as_tensor(tuple(raw_parameters), dtype=torch.float64)
    if raw.shape != (4,):
        raise ValueError("Pure_static_block_length raw_parameters must contain exactly four values")
    parameters = decode_pure_static_block_length_raw_parameters(
        raw, lapse_max=registry.lapse_max, epsilon=registry.parameter_epsilon
    )
    parts: list[pd.DataFrame] = []
    for (_, _), frame in canonical_trials.groupby(
        ["split_role", "session_id"], sort=False, observed=False
    ):
        frame = frame.sort_values("trial_index").reset_index(drop=True)
        session = pure_static_block_length_session_trials_from_frame(
            frame, split_role=str(frame.split_role.iloc[0])
        )
        with torch.no_grad():
            evaluation = evaluate_pure_static_block_length_session(
                session, parameters, registry.task_moments,
                first_long_probability=registry.first_long_probability,
                log_probability_epsilon=registry.log_probability_epsilon,
            )
        prediction = evaluation.predictions
        model_columns = {
            "model_probability_long": prediction.probability_long.cpu().numpy(),
            "model_non_lapse_probability_long": prediction.non_lapse_probability_long.cpu().numpy(),
            "model_prior_long": prediction.prior_long.cpu().numpy(),
            "model_emission_normalizer": prediction.emission_normalizer.cpu().numpy(),
        }
        prototypes = prediction.subjective_prototypes.detach().cpu().numpy()
        for index, state in enumerate(registry.state_order):
            model_columns[f"model_pre_choice_probability_{state}"] = prediction.pre_choice_block_probability[:, index].cpu().numpy()
            model_columns[f"model_post_feedback_probability_{state}"] = prediction.post_feedback_block_probability[:, index].cpu().numpy()
            model_columns[f"model_subjective_prototype_{state}"] = float(prototypes[index])
        model_columns["per_trial_negative_log_likelihood"] = evaluation.per_trial_negative_log_likelihood.cpu().numpy()
        model_columns["model_evaluated"] = prediction.valid_choice_mask.cpu().numpy()
        model_columns["model_feedback_updated"] = prediction.feedback_update_mask.cpu().numpy()
        part = pd.concat((frame.copy(), pd.DataFrame(model_columns, index=frame.index)), axis=1)
        parts.append(part)
    result = pd.concat(parts, ignore_index=True)
    probability = pd.to_numeric(result.model_probability_long, errors="coerce")
    choice = pd.to_numeric(result.choice_long, errors="coerce")
    category = pd.to_numeric(result.category_long, errors="coerce")
    derived = pd.DataFrame(index=result.index)
    derived["trial_type"] = np.select([category.eq(0), category.eq(1)], ["short", "long"], default="undefined")
    derived["block_type"] = result["true_block"].map(
        {"N": "neutral", "S": "short_block", "L": "long_block"}
    ).fillna("undefined")
    derived["model_probability_correct"] = np.where(
        category.eq(1), probability, np.where(category.eq(0), 1 - probability, np.nan)
    )
    derived["mouse_correct"] = np.where(
        choice.isin([0, 1]) & category.isin([0, 1]), (choice == category).astype(float), np.nan
    )
    derived["model_choice_long"] = np.where(probability.notna(), (probability >= 0.5).astype(float), np.nan)
    derived["model_choice_correct"] = np.where(
        probability.notna() & category.isin([0, 1]),
        (derived["model_choice_long"] == category).astype(float), np.nan,
    )
    result["model_probability_true_block"] = np.nan
    for state in registry.state_order:
        selected = result.true_block.eq(state)
        result.loc[selected, "model_probability_true_block"] = result.loc[selected, f"model_pre_choice_probability_{state}"]
    for name, value in zip(PURE_STATIC_BLOCK_LENGTH_PARAMETER_NAMES, parameters.as_tensor().tolist(), strict=True):
        derived[f"fitted_{name}"] = float(value)
    hazard = float(parameters.hazard)
    derived["fitted_hazard"] = hazard
    derived["fitted_biased_hazard"] = hazard
    derived["derived_neutral_hazard"] = hazard / 2.0
    derived["fitted_subjective_mean_block_duration_trials"] = geometric_mean_duration(hazard)
    derived["fitted_biased_mean_block_duration_trials"] = geometric_mean_duration(hazard)
    derived["derived_neutral_mean_block_duration_trials"] = geometric_mean_duration(hazard, scale=2.0)
    derived["fitted_delta0_distance_from_log4"] = abs(float(parameters.delta0) - np.log(4.0))
    result = pd.concat((result, derived), axis=1)
    sort_columns = [name for name in ("split_role", "session_date", "session_id", "trial_index") if name in result]
    return result.sort_values(sort_columns).reset_index(drop=True)


def fitted_parameter_summary(constrained_parameters: Iterable[float]) -> dict[str, float | None]:
    """Readable fitted values plus derived hazards, mean durations, and prototypes (M2's own keys)."""

    fitted = dict(zip(PURE_STATIC_BLOCK_LENGTH_PARAMETER_NAMES, (float(v) for v in constrained_parameters), strict=True))
    fitted["hazard"] = float(torch.sigmoid(torch.tensor(fitted["ah"], dtype=torch.float64)))
    fitted["subjective_mean_block_duration_trials"] = geometric_mean_duration(fitted["hazard"])
    fitted["biased_hazard"] = fitted["hazard"]
    fitted["neutral_hazard"] = fitted["hazard"] / 2.0
    fitted["biased_mean_block_duration_trials"] = geometric_mean_duration(fitted["hazard"])
    fitted["neutral_mean_block_duration_trials"] = geometric_mean_duration(fitted["hazard"], scale=2.0)
    fitted["theta_N"] = 0.5
    fitted["theta_S"] = float(torch.sigmoid(torch.tensor(-fitted["delta0"], dtype=torch.float64)))
    fitted["theta_L"] = float(torch.sigmoid(torch.tensor(fitted["delta0"], dtype=torch.float64)))
    return fitted


def save_pure_static_block_length_analysis_outputs(
    predictions: pd.DataFrame,
    fit_summary: dict,
    results_directory: str | Path,
    *,
    test_unlocked: bool,
) -> dict:
    """Save Pure_static_block_length predictions, per-session performance, and model inventory."""

    output = Path(results_directory).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / "trial_predictions.csv", index=False)
    valid = predictions.loc[predictions["model_evaluated"].astype(bool)]
    performance = valid.groupby(["split_role", "session_id"], observed=False).agg(
        n_valid_decisions=("model_evaluated", "size"),
        mouse_accuracy=("mouse_correct", "mean"),
        model_expected_accuracy=("model_probability_correct", "mean"),
        model_mean_nll=("per_trial_negative_log_likelihood", "mean"),
        mean_prior_long=("model_prior_long", "mean"),
        mean_probability_true_block=("model_probability_true_block", "mean"),
    ).reset_index()
    performance.to_csv(output / "performance_summary.csv", index=False)
    winner_id = fit_summary.get("winner_start_id")
    winner = next((run for run in fit_summary.get("runs", []) if run["start_id"] == winner_id), None)
    fitted = None if winner is None else fitted_parameter_summary(winner["best_constrained_parameters"])
    summary = {
        "output_schema_version": "pure_static_block_length_output_v1",
        "model_id": fit_summary.get("model_id"),
        "mouse_id": fit_summary.get("mouse_id"),
        "winner_start_id": winner_id,
        "fitted_parameters": fitted,
        "state_order": ["N", "S", "L"],
        "prototype_policy": "static fitted prototypes (delta0), no learning; constant tied HMM hazard",
        "readout_policy": "no sensory evidence; probability matching on prior_long then category-dependent lapse",
        "state_reset": "xi_pre=one-hot(N) independently at every session",
        "feedback_order": "predict_choice_then_category_update_then_hmm_transition",
        "outer_objective": "choice_likelihood_only",
        "test_unlocked": test_unlocked,
        "saved_trial_count": int(len(predictions)),
        "saved_valid_decision_count": int(predictions["model_evaluated"].sum()),
    }
    destination = output / "model_output_summary.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return summary
