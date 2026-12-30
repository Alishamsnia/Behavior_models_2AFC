"""Pure_dynamic_block_length-specific contracts for the isolated chronological
sliding experiment. The generic windowing mechanics are unchanged and reused
from ``m0_sliding_window_v1.experiment``."""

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
    match_window_winners_to_test_sessions,
    partition_final_two_blocks,
    partition_session_blocks,
    prediction_performance,
    prepare_sliding_data,
)


PURE_DYNAMIC_BLOCK_LENGTH_PARAMETER_NAMES = (
    "ell_short", "ell_long", "ah", "delta0", "bh"
)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0.0, -values))


def _logit(probability: float) -> float:
    if not 0.0 < probability < 1.0:
        raise ValueError("Probability-scale Pure_dynamic_block_length means must lie strictly inside (0,1)")
    return float(np.log(probability) - np.log1p(-probability))


def aggregate_pure_dynamic_block_length_session_initializations(
    assignments: pd.DataFrame,
    windows: Sequence[SlidingWindow],
    winner_parameters: Mapping[int, Sequence[float]],
    *,
    run_length_center: int = 23,
    maximum_run_length: int = 65,
) -> pd.DataFrame:
    """Average Pure_dynamic_block_length winners on interpretable constrained
    coordinates (only used by the legacy_partitioned workflow -- the
    full_session_matched workflow uses the generic
    ``match_window_winners_to_test_sessions`` directly instead)."""

    if not windows:
        raise ValueError("At least one completed Pure_dynamic_block_length window is required")
    if run_length_center <= 0 or maximum_run_length < run_length_center:
        raise ValueError("Pure_dynamic_block_length run-length support is invalid")
    if set(winner_parameters) != {window.window_id for window in windows}:
        raise ValueError("Every Pure_dynamic_block_length window requires one winning parameter vector")
    final_window = windows[-1]
    final_values = np.asarray(winner_parameters[final_window.window_id], dtype=float)
    if final_values.shape != (5,) or not np.all(np.isfinite(final_values)):
        raise ValueError("Pure_dynamic_block_length window winners must contain five finite parameters")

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
        if matrix.shape != (len(used), 5) or not np.all(np.isfinite(matrix)):
            raise ValueError("Every Pure_dynamic_block_length winner must contain five finite parameters")
        if np.any(matrix[:, 3] <= 0.0) or np.any(matrix[:, 4] <= 0.0):
            raise ValueError("Every Pure_dynamic_block_length winner requires positive delta0 and bh")

        mean = matrix.mean(axis=0)
        center_hazards = _sigmoid(matrix[:, 2])
        theta_long_values = _sigmoid(matrix[:, 3])
        mean_center_hazard = float(center_hazards.mean())
        mean_theta_long = float(theta_long_values.mean())
        mean[2] = _logit(mean_center_hazard)
        mean[3] = _logit(mean_theta_long)
        if mean[3] <= 0.0 or mean[4] <= 0.0:
            raise ValueError("Mean Pure_dynamic_block_length dynamic parameters violate their constraints")

        run_one_hazards = _sigmoid(matrix[:, 2] + matrix[:, 4] * (1.0 - run_length_center))
        tail_hazards = _sigmoid(matrix[:, 2] + matrix[:, 4] * (maximum_run_length - run_length_center))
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
                "mean_common_center_hazard_and_static_prototype_no_learning"
            ),
            "initial_biased_hazard_at_center": mean_center_hazard,
            "window_sd_biased_hazard_at_center": float(center_hazards.std(ddof=0)),
            "window_min_biased_hazard_at_center": float(center_hazards.min()),
            "window_max_biased_hazard_at_center": float(center_hazards.max()),
            "window_mean_biased_hazard_r1": float(run_one_hazards.mean()),
            "window_min_biased_hazard_r1": float(run_one_hazards.min()),
            "window_max_biased_hazard_r1": float(run_one_hazards.max()),
            "window_mean_biased_hazard_at_tail": float(tail_hazards.mean()),
            "window_min_biased_hazard_at_tail": float(tail_hazards.min()),
            "window_max_biased_hazard_at_tail": float(tail_hazards.max()),
            "initial_theta_N": 0.5,
            "initial_theta_S": 1.0 - mean_theta_long,
            "initial_theta_L": mean_theta_long,
        }
        for index, name in enumerate(PURE_DYNAMIC_BLOCK_LENGTH_PARAMETER_NAMES):
            row[f"initial_{name}"] = float(mean[index])
            row[f"window_sd_{name}"] = float(coordinate_sd[index])
            row[f"window_min_{name}"] = float(matrix[:, index].min())
            row[f"window_max_{name}"] = float(matrix[:, index].max())
        rows.append(row)
    return pd.DataFrame(rows)


__all__ = [
    "BlockPartition", "FULL_SESSION_MATCHED_WORKFLOW", "LEGACY_PARTITIONED_WORKFLOW",
    "PURE_DYNAMIC_BLOCK_LENGTH_PARAMETER_NAMES", "PreparedSlidingData", "SlidingWindow",
    "WORKFLOW_CHOICES", "aggregate_pure_dynamic_block_length_session_initializations",
    "build_sliding_windows", "match_window_winners_to_test_sessions",
    "partition_final_two_blocks", "partition_session_blocks",
    "prediction_performance", "prepare_sliding_data",
]
