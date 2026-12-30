"""Hazard, duration, tail-occupancy, and numerical diagnostics for
Pure_dynamic_block_length_v1."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import torch

from .analysis import build_pure_dynamic_block_length_hazard_curve
from .session import evaluate_pure_dynamic_block_length_mouse_objective


@dataclass(frozen=True)
class PureDynamicBlockLengthHazardDurationSummary:
    """Human-readable summaries of the tied biased and neutral duration laws."""

    hazard_r1: float
    hazard_r10: float
    hazard_r20: float
    hazard_r23: float
    hazard_r65: float
    implied_mean_duration: float
    implied_duration_q10: int | float
    implied_duration_q25: int | float
    implied_duration_median: int | float
    implied_duration_q75: int | float
    implied_duration_q90: int | float
    implied_duration_q95: int | float
    probability_duration_at_least_65: float
    neutral_hazard_r1: float
    neutral_hazard_r10: float
    neutral_hazard_r20: float
    neutral_hazard_r23: float
    neutral_hazard_r65: float
    neutral_implied_mean_duration: float
    neutral_implied_duration_q10: int | float
    neutral_implied_duration_q25: int | float
    neutral_implied_duration_median: int | float
    neutral_implied_duration_q75: int | float
    neutral_implied_duration_q90: int | float
    neutral_implied_duration_q95: int | float
    neutral_probability_duration_at_least_65: float
    truncation_approximation: str

    def as_dict(self) -> dict[str, object]:
        result = asdict(self)
        # A numerically zero tail hazard can imply infinite durations. Keep
        # the JSON export valid and identify those statistics explicitly.
        nonfinite = [name for name, value in result.items()
                     if isinstance(value, float) and not np.isfinite(value)]
        for name in nonfinite:
            result[name] = None
        if nonfinite:
            result["nonfinite_duration_statistics"] = nonfinite
        return result


def build_pure_dynamic_block_length_implied_duration_distribution(
    raw_parameters: Iterable[float],
    registry,
    *,
    block_state: str = "biased",
    maximum_duration: int = 5000,
    remaining_probability_tolerance: float = 1e-12,
) -> pd.DataFrame:
    """Return the duration PMF for the tied biased or neutral hazard.

    Durations 1--64 use their individual hazards. From duration 65 onward the
    registered approximation freezes the hazard at h(65). ``maximum_duration``
    is a hard row limit, not a limit on the model's duration support. Residual
    mass is reported in the last row and table attributes; summaries evaluate
    the remaining geometric tail analytically without renormalizing this table.
    """

    if block_state not in {"biased", "neutral"}:
        raise ValueError("block_state must be 'biased' or 'neutral'")
    if not isinstance(maximum_duration, (int, np.integer)):
        raise TypeError("maximum_duration must be an integer")
    if maximum_duration < registry.maximum_represented_run_length:
        raise ValueError("maximum_duration must include the represented tail")
    if not 0.0 < remaining_probability_tolerance < 1.0:
        raise ValueError("remaining_probability_tolerance must lie in (0,1)")
    curve = build_pure_dynamic_block_length_hazard_curve(raw_parameters, registry)
    hazards = curve[f"{block_state}_hazard"].to_numpy(float)
    cap = registry.maximum_represented_run_length
    log_survival = 0.0
    rows: list[dict[str, float | int | bool | str]] = []
    for duration in range(1, maximum_duration + 1):
        index = min(duration, cap) - 1
        hazard = float(hazards[index])
        survival = float(np.exp(log_survival))
        with np.errstate(divide="ignore"):
            log_survival_after = log_survival + float(np.log1p(-hazard))
        rows.append({
            "duration_trials": duration, "hazard": hazard, "block_state": block_state,
            "probability": survival * hazard, "survival_probability_at_start": survival,
            "uses_frozen_tail_hazard": duration >= cap,
            "remaining_probability_after_duration": float(np.exp(log_survival_after)),
            "cumulative_probability": float(-np.expm1(log_survival_after)),
        })
        log_survival = log_survival_after
        if log_survival <= np.log(remaining_probability_tolerance):
            break
    result = pd.DataFrame(rows)
    result.attrs.update({
        "unallocated_tail_probability": float(np.exp(log_survival)),
        "remaining_probability_tolerance": remaining_probability_tolerance,
        "table_truncated": bool(log_survival > np.log(remaining_probability_tolerance)),
        "maximum_duration": int(maximum_duration),
        "frozen_tail_hazard": float(hazards[-1]),
        "tail_policy": "geometric_tail_retained_analytically_not_renormalized",
    })
    return result


def _duration_statistics(hazards: np.ndarray) -> tuple:
    """Exact survival-sum mean and quantiles, including the infinite tail.

    If K is the tail's first duration, P(D>=K)=S_K, then the tail contributes
    S_K/h_K to E[D]. Its quantiles follow from S_K*(1-h_K)**n.
    """

    with np.errstate(divide="ignore"):
        log_survival_after_prefix = np.cumsum(np.log1p(-hazards[:-1]))
    log_survival_at_tail = float(log_survival_after_prefix[-1])
    log_survival_before_prefix = np.concatenate(([0.0], log_survival_after_prefix[:-1]))
    tail_hazard = float(hazards[-1])
    if np.isneginf(log_survival_at_tail):
        tail_mean = 0.0
    elif tail_hazard == 0.0:
        tail_mean = float("inf")
    else:
        with np.errstate(over="ignore"):
            tail_mean = float(np.exp(log_survival_at_tail - np.log(tail_hazard)))
    mean = float(np.exp(log_survival_before_prefix).sum()) + tail_mean

    def quantile(probability: float) -> int | float:
        log_target = float(np.log1p(-probability))
        crossed = np.flatnonzero(log_survival_after_prefix <= log_target)
        if crossed.size:
            return int(crossed[0]) + 1
        if tail_hazard == 0.0:
            return float("inf")
        if tail_hazard == 1.0:
            return len(hazards)
        with np.errstate(over="ignore"):
            steps = (log_target - log_survival_at_tail) / np.log1p(-tail_hazard)
        if not np.isfinite(steps):
            return float("inf")
        return len(hazards) - 1 + max(1, int(np.ceil(steps)))

    return (mean, *(quantile(p) for p in (.10, .25, .50, .75, .90, .95)),
            float(np.exp(log_survival_at_tail)))


def summarize_pure_dynamic_block_length_hazard_duration(
    raw_parameters: Iterable[float], registry
) -> PureDynamicBlockLengthHazardDurationSummary:
    """Summarize landmark hazards and quantiles of the implied duration law."""

    curve = build_pure_dynamic_block_length_hazard_curve(raw_parameters, registry).set_index("represented_run_length")

    biased = _duration_statistics(curve.biased_hazard.to_numpy(float))
    neutral = _duration_statistics(curve.neutral_hazard.to_numpy(float))
    return PureDynamicBlockLengthHazardDurationSummary(
        hazard_r1=float(curve.loc[1, "biased_hazard"]), hazard_r10=float(curve.loc[10, "biased_hazard"]),
        hazard_r20=float(curve.loc[20, "biased_hazard"]), hazard_r23=float(curve.loc[23, "biased_hazard"]),
        hazard_r65=float(curve.loc[65, "biased_hazard"]),
        implied_mean_duration=biased[0], implied_duration_q10=biased[1], implied_duration_q25=biased[2],
        implied_duration_median=biased[3], implied_duration_q75=biased[4], implied_duration_q90=biased[5],
        implied_duration_q95=biased[6], probability_duration_at_least_65=biased[7],
        neutral_hazard_r1=float(curve.loc[1, "neutral_hazard"]), neutral_hazard_r10=float(curve.loc[10, "neutral_hazard"]),
        neutral_hazard_r20=float(curve.loc[20, "neutral_hazard"]), neutral_hazard_r23=float(curve.loc[23, "neutral_hazard"]),
        neutral_hazard_r65=float(curve.loc[65, "neutral_hazard"]),
        neutral_implied_mean_duration=neutral[0], neutral_implied_duration_q10=neutral[1],
        neutral_implied_duration_q25=neutral[2], neutral_implied_duration_median=neutral[3],
        neutral_implied_duration_q75=neutral[4], neutral_implied_duration_q90=neutral[5],
        neutral_implied_duration_q95=neutral[6], neutral_probability_duration_at_least_65=neutral[7],
        truncation_approximation="hazard_frozen_at_h65_for_all_true_run_lengths_at_or_above_65",
    )


def summarize_pure_dynamic_block_length_prediction_diagnostics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate tail use, support checks, and numerical errors per split/session."""

    required = {
        "split_role", "session_id", "model_tail_probability_pre",
        "model_pre_state_normalization_error", "model_post_state_normalization_error",
        "model_transition_normalization_error", "model_unreachable_support_mass_pre",
        "model_unreachable_support_mass_post",
    }
    if missing := required.difference(predictions.columns):
        raise KeyError(f"Pure_dynamic_block_length prediction diagnostics missing columns: {sorted(missing)}")
    data = predictions.copy()
    data["absolute_transition_normalization_error"] = pd.to_numeric(
        data.model_transition_normalization_error, errors="coerce"
    ).abs()
    return data.groupby(["split_role", "session_id"], observed=False).agg(
        timeline_trials=("model_tail_probability_pre", "size"),
        mean_tail_probability_pre=("model_tail_probability_pre", "mean"),
        maximum_tail_probability_pre=("model_tail_probability_pre", "max"),
        maximum_pre_state_normalization_error=("model_pre_state_normalization_error", "max"),
        maximum_post_state_normalization_error=("model_post_state_normalization_error", "max"),
        maximum_transition_normalization_error=("absolute_transition_normalization_error", "max"),
        maximum_unreachable_support_mass_pre=("model_unreachable_support_mass_pre", "max"),
        maximum_unreachable_support_mass_post=("model_unreachable_support_mass_post", "max"),
    ).reset_index()


def evaluate_pure_dynamic_block_length_truncation_sensitivity(
    sessions,
    raw_parameters: Iterable[float],
    registry,
    *,
    maximum_run_lengths: Iterable[int] = (65, 75, 100),
) -> pd.DataFrame:
    """Re-evaluate a fitted checkpoint under larger capped-tail state spaces.

    Parameters are held fixed. This is a diagnostic of the numerical
    representation, not a refit and not a change to the registered Rmax=65
    model.
    """

    records = tuple(sessions)
    if not records:
        raise ValueError("Truncation sensitivity requires nonempty sessions")
    role = records[0].split_role
    if any(item.split_role != role for item in records) or role == "test":
        raise ValueError("Truncation sensitivity requires one non-test split")
    raw = torch.as_tensor(tuple(raw_parameters), dtype=torch.float64)
    maxima = tuple(int(value) for value in maximum_run_lengths)
    if not maxima or any(value < registry.run_length_center for value in maxima):
        raise ValueError("Every sensitivity cap must be at least the run-length center")
    rows = []
    with torch.no_grad():
        for maximum in maxima:
            objective = evaluate_pure_dynamic_block_length_mouse_objective(
                records, raw, registry.task_moments,
                objective_weighting=registry.objective_weighting,
                required_split_role=role, lapse_max=registry.lapse_max,
                parameter_epsilon=registry.parameter_epsilon,
                run_length_center=registry.run_length_center, maximum_run_length=maximum,
                first_long_probability=registry.first_long_probability,
                log_probability_epsilon=registry.log_probability_epsilon,
            )
            rows.append({
                "split_role": role, "maximum_run_length": maximum, "mean_nll": float(objective.loss),
                "mean_tail_probability_pre": objective.mean_tail_probability_pre,
                "maximum_tail_probability_pre": objective.maximum_tail_probability_pre,
                "valid_trial_count": objective.total_valid_trial_count,
            })
    result = pd.DataFrame(rows)
    registered = result.loc[result.maximum_run_length.eq(registry.maximum_represented_run_length), "mean_nll"]
    baseline = float(registered.iloc[0]) if not registered.empty else float(result.mean_nll.iloc[0])
    result["delta_mean_nll_from_registered_rmax65"] = result.mean_nll - baseline
    return result
