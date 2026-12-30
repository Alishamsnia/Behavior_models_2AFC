"""Fixed and profiled post-fit identifiability diagnostics for
Pure_static_block_length_v1.

The fixed slice is M2_hmm_static_v1's own ``(ah,delta0)`` surface
(``m0_sensory_v1.model.m2_identifiability.evaluate_m2_hazard_contrast_surface``):
same axes, half-widths (2.0 and 1.25), ``10*epsilon`` contrast floor, loop
order, and output columns. Grid points replace only the two grid coordinates
of the fitted raw vector; every other raw coordinate is kept bit-for-bit
(decoding and re-encoding would lose information when a lapse sigmoid rounds
to 0/1), exactly as in Pure_dynamic_block_length_v1.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
import torch

from .parameters import (
    PURE_STATIC_BLOCK_LENGTH_PARAMETER_ORDER,
    decode_pure_static_block_length_raw_parameters,
)
from .session import PureStaticBlockLengthSessionTrials, evaluate_pure_static_block_length_mouse_objective


_GRID_INDEX = {"ah": 2, "delta0": 3}


def _validated(sessions, raw, grid_points):
    records = tuple(sessions)
    if not records or raw.shape != (4,):
        raise ValueError("Pure_static_block_length surface requires sessions and a raw four-vector")
    if grid_points < 3:
        raise ValueError("Pure_static_block_length surface requires at least three grid points per axis")
    roles = {item.split_role for item in records}
    if len(roles) != 1 or "test" in roles:
        raise ValueError("Pure_static_block_length surfaces may use only one non-test split")
    return records, next(iter(roles))


def _objective(records, raw, registry, role):
    return evaluate_pure_static_block_length_mouse_objective(
        records, raw, registry.task_moments,
        objective_weighting=registry.objective_weighting,
        required_split_role=role, lapse_max=registry.lapse_max,
        parameter_epsilon=registry.parameter_epsilon,
        first_long_probability=registry.first_long_probability,
        log_probability_epsilon=registry.log_probability_epsilon,
    )


def _raw_at_point(best_raw, ah, delta0, registry):
    """Replace only ``ah`` and ``delta0``; preserve all other raw values exactly."""

    raw = best_raw.detach().clone()
    raw[_GRID_INDEX["ah"]] = raw.new_tensor(ah)
    shifted = raw.new_tensor(delta0) - registry.parameter_epsilon
    if not bool(torch.isfinite(shifted) & (shifted > 0)):
        raise ValueError("Grid coordinate delta0 must exceed parameter_epsilon")
    raw[_GRID_INDEX["delta0"]] = shifted + torch.log(-torch.expm1(-shifted))
    return raw


def _grid(best, registry, grid_points, ah_half_width, delta0_half_width):
    ah_values = np.linspace(best[2] - ah_half_width, best[2] + ah_half_width, grid_points)
    delta_values = np.linspace(
        max(registry.parameter_epsilon * 10.0, best[3] - delta0_half_width),
        best[3] + delta0_half_width,
        grid_points,
    )
    return ah_values, delta_values


def evaluate_pure_static_block_length_hazard_contrast_surface(
    sessions: Iterable[PureStaticBlockLengthSessionTrials],
    best_raw_parameters: torch.Tensor,
    registry,
    *,
    grid_points: int = 15,
    ah_half_width: float = 2.0,
    delta0_half_width: float = 1.25,
) -> pd.DataFrame:
    """Evaluate the fixed-other-two post-fit ``(ah,delta0)`` loss slice on one non-test split."""

    records, role = _validated(sessions, best_raw_parameters, grid_points)
    if not np.isfinite(ah_half_width) or not np.isfinite(delta0_half_width) or ah_half_width <= 0.0 or delta0_half_width <= 0.0:
        raise ValueError("Pure_static_block_length surface half-widths must be positive")
    best = decode_pure_static_block_length_raw_parameters(
        best_raw_parameters, lapse_max=registry.lapse_max, epsilon=registry.parameter_epsilon
    ).as_tensor().detach().cpu().numpy()
    ah_values, delta_values = _grid(best, registry, grid_points, ah_half_width, delta0_half_width)
    rows = []
    with torch.no_grad():
        for delta0 in delta_values:
            for ah in ah_values:
                raw = _raw_at_point(best_raw_parameters, float(ah), float(delta0), registry)
                objective = _objective(records, raw, registry, role)
                theta_long = float(torch.sigmoid(torch.tensor(delta0, dtype=torch.float64)))
                rows.append({
                    "ah": float(ah),
                    "hazard": float(torch.sigmoid(torch.tensor(ah, dtype=torch.float64))),
                    "delta0": float(delta0),
                    "theta_short": 1.0 - theta_long,
                    "theta_long": theta_long,
                    "mean_nll": float(objective.loss),
                })
    result = pd.DataFrame(rows)
    result["delta_mean_nll_from_grid_minimum"] = result.mean_nll - result.mean_nll.min()
    result["fitted_ah"] = float(best[2])
    result["fitted_delta0"] = float(best[3])
    result["split_role"] = role
    result["surface_type"] = "fixed_other_two_post_fit_objective_slice"
    return result


def profile_pure_static_block_length_hazard_contrast_surface(
    sessions: Iterable[PureStaticBlockLengthSessionTrials],
    best_raw_parameters: torch.Tensor,
    registry,
    *,
    grid_points: int = 7,
    maximum_lbfgs_steps: int = 40,
    ah_half_width: float = 2.0,
    delta0_half_width: float = 1.25,
) -> pd.DataFrame:
    """Profile ``(ah,delta0)`` by L-BFGS optimization of the two lapse rates at every grid point."""

    records, role = _validated(sessions, best_raw_parameters, grid_points)
    if maximum_lbfgs_steps <= 0:
        raise ValueError("maximum_lbfgs_steps must be positive")
    surface = evaluate_pure_static_block_length_hazard_contrast_surface(
        records, best_raw_parameters, registry, grid_points=grid_points,
        ah_half_width=ah_half_width, delta0_half_width=delta0_half_width,
    )
    mask = best_raw_parameters.new_ones(4)
    mask[list(_GRID_INDEX.values())] = 0.0
    rows = []
    for point in surface.itertuples(index=False):
        fixed_raw = _raw_at_point(best_raw_parameters, float(point.ah), float(point.delta0), registry)
        free_raw = best_raw_parameters.detach().clone().requires_grad_(True)
        optimizer = torch.optim.LBFGS(
            [free_raw], lr=1.0, max_iter=maximum_lbfgs_steps, history_size=10,
            line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-12,
        )

        def closure():
            optimizer.zero_grad(set_to_none=True)
            candidate = free_raw * mask + fixed_raw * (1.0 - mask)
            loss = _objective(records, candidate, registry, role).loss
            loss.backward()
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            profiled_raw = free_raw * mask + fixed_raw * (1.0 - mask)
            objective = _objective(records, profiled_raw, registry, role)
            decoded = decode_pure_static_block_length_raw_parameters(
                profiled_raw, lapse_max=registry.lapse_max, epsilon=registry.parameter_epsilon
            ).as_tensor()
        row = {
            "ah": float(point.ah), "delta0": float(point.delta0),
            "mean_nll": float(objective.loss), "split_role": role,
            "profile_optimizer": "torch_full_batch_lbfgs_strong_wolfe",
        }
        for index, name in enumerate(PURE_STATIC_BLOCK_LENGTH_PARAMETER_ORDER):
            row[f"profiled_{name}"] = float(decoded[index])
        rows.append(row)
    result = pd.DataFrame(rows)
    result["delta_mean_nll_from_grid_minimum"] = result.mean_nll - result.mean_nll.min()
    result["surface_type"] = "profiled_ah_by_delta0"
    return result
