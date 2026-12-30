"""Pure_static_block_length-specific contracts for the isolated chronological
sliding experiment. The generic windowing mechanics, including the
fine-tuning open-bound clamp, are unchanged and reused from
``m0_sliding_window_v1.experiment`` -- the same functions M2_hmm_static_v1's
sliding experiment uses."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from m0_sliding_window_v1.experiment import (
    BlockPartition,
    FULL_SESSION_MATCHED_WORKFLOW,
    LEGACY_PARTITIONED_WORKFLOW,
    PreparedSlidingData,
    SlidingWindow,
    WORKFLOW_CHOICES,
    build_sliding_windows,
    clamp_fine_tune_initialization,
    match_window_winners_to_test_sessions,
    partition_final_two_blocks,
    partition_session_blocks,
    prediction_performance,
    prepare_sliding_data,
)


PURE_STATIC_BLOCK_LENGTH_PARAMETER_NAMES = ("ell_short", "ell_long", "ah", "delta0")


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0.0, -values))


def _logit(probability: float) -> float:
    if not 0.0 < probability < 1.0:
        raise ValueError("Probability-scale Pure_static_block_length means must lie strictly inside (0,1)")
    return float(np.log(probability) - np.log1p(-probability))


def _logit_of_mean_sigmoid(logits: np.ndarray, mean_probability: float) -> float:
    """Preserve the legacy arithmetic in the interior; recover rounded tails.

    logit(mean(sigmoid(x))) = logsumexp(log(sigmoid(x)))
                            - logsumexp(log(sigmoid(-x))).
    The fallback retains finite logits when their mean probability rounds to
    0 or 1, without clipping the probability or discarding the fitted scale.
    """

    if 0.0 < mean_probability < 1.0:
        return _logit(mean_probability)
    log_probability = -np.logaddexp(0.0, -logits)
    log_complement = -np.logaddexp(0.0, logits)
    return float(np.logaddexp.reduce(log_probability) - np.logaddexp.reduce(log_complement))


def aggregate_pure_static_block_length_session_initializations(
    assignments: pd.DataFrame,
    windows: Sequence[SlidingWindow],
    winner_parameters: Mapping[int, Sequence[float]],
) -> pd.DataFrame:
    """Average winners on interpretable scales, exactly as M2_hmm_static does.

    Only used by the legacy_partitioned workflow (the full_session_matched
    workflow uses the generic ``match_window_winners_to_test_sessions``).
    The lapse rates are averaged directly; the biased hazard and the long
    subjective prototype are averaged as probabilities and converted back to
    ``ah`` and positive ``delta0`` (``aggregate_m2_session_initializations``'s
    rules). Tail sessions without training-window membership use the final
    chronological winner.
    """

    if not windows:
        raise ValueError("At least one completed Pure_static_block_length window is required")
    if set(winner_parameters) != {window.window_id for window in windows}:
        raise ValueError("Every Pure_static_block_length window requires one winning parameter vector")
    final_window = windows[-1]
    final_values = np.asarray(winner_parameters[final_window.window_id], dtype=float)
    if final_values.shape != (4,) or not np.all(np.isfinite(final_values)):
        raise ValueError("Pure_static_block_length window winners must contain four finite parameters")

    rows: list[dict[str, object]] = []
    for assignment in assignments.sort_values("chronological_rank").itertuples(index=False):
        session_id = str(assignment.session_id)
        contributors = [
            window.window_id for window in windows
            if session_id in window.training_session_ids
        ]
        fallback = not contributors
        used = contributors or [final_window.window_id]
        matrix = np.asarray([winner_parameters[item] for item in used], dtype=float)
        if matrix.shape != (len(used), 4) or not np.all(np.isfinite(matrix)):
            raise ValueError("Every Pure_static_block_length winner must contain four finite parameters")
        if np.any(matrix[:, 3] <= 0.0):
            raise ValueError("Every Pure_static_block_length winner requires positive delta0")

        mean = matrix.mean(axis=0)
        hazard_values = _sigmoid(matrix[:, 2])
        theta_long_values = _sigmoid(matrix[:, 3])
        mean_hazard = float(hazard_values.mean())
        mean_theta_long = float(theta_long_values.mean())
        mean[2] = _logit_of_mean_sigmoid(matrix[:, 2], mean_hazard)
        mean[3] = _logit_of_mean_sigmoid(matrix[:, 3], mean_theta_long)
        if mean[3] <= 0.0:
            raise ValueError("Mean Pure_static_block_length subjective contrast must remain positive")
        coordinate_sd = matrix.std(axis=0, ddof=0)
        row: dict[str, object] = {
            "mouse_id": str(assignment.mouse_id),
            "session_id": session_id,
            "chronological_rank": int(assignment.chronological_rank),
            "contributing_window_ids": ";".join(str(item) for item in used),
            "n_contributing_windows": len(used),
            "initialization_policy": (
                "final_window_winner_fallback_no_training_membership"
                if fallback else
                "mean_common_parameters_hazard_and_subjective_prototype"
            ),
            "initial_hazard": mean_hazard,
            "window_sd_hazard": float(hazard_values.std(ddof=0)),
            "window_min_hazard": float(hazard_values.min()),
            "window_max_hazard": float(hazard_values.max()),
            "initial_theta_N": 0.5,
            "initial_theta_S": 1.0 - mean_theta_long,
            "initial_theta_L": mean_theta_long,
            "window_sd_theta_L": float(theta_long_values.std(ddof=0)),
            "window_min_theta_L": float(theta_long_values.min()),
            "window_max_theta_L": float(theta_long_values.max()),
        }
        for index, name in enumerate(PURE_STATIC_BLOCK_LENGTH_PARAMETER_NAMES):
            row[f"initial_{name}"] = float(mean[index])
            row[f"window_sd_{name}"] = float(coordinate_sd[index])
            row[f"window_min_{name}"] = float(matrix[:, index].min())
            row[f"window_max_{name}"] = float(matrix[:, index].max())
        rows.append(row)
    return pd.DataFrame(rows)


__all__ = [
    "BlockPartition", "FULL_SESSION_MATCHED_WORKFLOW", "LEGACY_PARTITIONED_WORKFLOW",
    "PURE_STATIC_BLOCK_LENGTH_PARAMETER_NAMES", "PreparedSlidingData", "SlidingWindow",
    "WORKFLOW_CHOICES", "aggregate_pure_static_block_length_session_initializations",
    "build_sliding_windows", "clamp_fine_tune_initialization", "match_window_winners_to_test_sessions",
    "partition_final_two_blocks", "partition_session_blocks",
    "prediction_performance", "prepare_sliding_data",
]
