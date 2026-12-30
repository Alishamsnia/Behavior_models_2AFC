"""Fixed and profiled post-fit identifiability diagnostics for
Pure_dynamic_block_length_v1."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
import torch

from .parameters import (
    PURE_DYNAMIC_BLOCK_LENGTH_PARAMETER_ORDER,
    decode_pure_dynamic_block_length_raw_parameters,
)
from .session import PureDynamicBlockLengthSessionTrials, evaluate_pure_dynamic_block_length_mouse_objective


_DYNAMIC_INDEX = {"ah": 2, "delta0": 3, "bh": 4}


def _validated(sessions, raw, grid_points):
    records = tuple(sessions)
    if not records or raw.shape != (5,):
        raise ValueError("Pure_dynamic_block_length surface requires sessions and a raw five-vector")
    if grid_points < 3:
        raise ValueError("Pure_dynamic_block_length surface requires at least three grid points per axis")
    roles = {item.split_role for item in records}
    if len(roles) != 1 or "test" in roles:
        raise ValueError("Pure_dynamic_block_length surfaces may use only one non-test split")
    return records, next(iter(roles))


def _objective(records, raw, registry, role):
    return evaluate_pure_dynamic_block_length_mouse_objective(
        records, raw, registry.task_moments,
        objective_weighting=registry.objective_weighting,
        required_split_role=role, lapse_max=registry.lapse_max,
        parameter_epsilon=registry.parameter_epsilon,
        run_length_center=registry.run_length_center,
        maximum_run_length=registry.maximum_represented_run_length,
        first_long_probability=registry.first_long_probability,
        log_probability_epsilon=registry.log_probability_epsilon,
    )


def _axes(best, registry, points, widths):
    epsilon = max(np.nextafter(float(registry.parameter_epsilon), np.inf), 1e-8)
    return {
        "ah": np.linspace(best[2] - widths["ah"], best[2] + widths["ah"], points),
        "delta0": np.linspace(max(epsilon, best[3] - widths["delta0"]), best[3] + widths["delta0"], points),
        "bh": np.linspace(max(epsilon, best[4] - widths["bh"]), best[4] + widths["bh"], points),
    }


def _raw_at_point(best_raw, point, registry):
    """Replace only grid coordinates; preserve all other raw values exactly.

    Decoding and re-encoding untouched coordinates loses information when a
    sigmoid rounds to 0/1 or a softplus rounds to the registered epsilon.
    """

    raw = best_raw.detach().clone()
    for name, value in point.items():
        coordinate = raw.new_tensor(value)
        if name != "ah":
            coordinate = coordinate - registry.parameter_epsilon
            if not bool(torch.isfinite(coordinate) & (coordinate > 0)):
                raise ValueError(f"Grid coordinate {name} must exceed parameter_epsilon")
            coordinate = coordinate + torch.log(-torch.expm1(-coordinate))
        raw[_DYNAMIC_INDEX[name]] = coordinate
    return raw


def evaluate_pure_dynamic_block_length_dynamic_surface(
    sessions: Iterable[PureDynamicBlockLengthSessionTrials],
    best_raw_parameters: torch.Tensor,
    registry,
    *,
    pair: tuple[str, str] = ("ah", "bh"),
    grid_points: int = 15,
    ah_half_width: float = 2.0,
    delta0_half_width: float = 1.0,
    bh_half_width: float = 0.20,
) -> pd.DataFrame:
    """Evaluate a fixed-other-three loss slice on training or validation data."""

    records, role = _validated(sessions, best_raw_parameters, grid_points)
    if len(pair) != 2 or pair[0] == pair[1] or any(name not in _DYNAMIC_INDEX for name in pair):
        raise ValueError("pair must contain two distinct Pure_dynamic_block_length dynamic coordinates")
    widths = {"ah": ah_half_width, "delta0": delta0_half_width, "bh": bh_half_width}
    if any(not np.isfinite(value) or float(value) <= 0 for value in widths.values()):
        raise ValueError("Pure_dynamic_block_length surface half-widths must be positive")
    best = decode_pure_dynamic_block_length_raw_parameters(
        best_raw_parameters, lapse_max=registry.lapse_max, epsilon=registry.parameter_epsilon
    ).as_tensor().detach().cpu().numpy()
    axes = _axes(best, registry, grid_points, widths)
    rows = []
    with torch.no_grad():
        for first in axes[pair[0]]:
            for second in axes[pair[1]]:
                raw = _raw_at_point(
                    best_raw_parameters, {pair[0]: float(first), pair[1]: float(second)}, registry
                )
                objective = _objective(records, raw, registry, role)
                rows.append({
                    pair[0]: float(first), pair[1]: float(second), "mean_nll": float(objective.loss),
                    "mean_tail_probability_pre": objective.mean_tail_probability_pre, "split_role": role,
                })
    result = pd.DataFrame(rows)
    result["delta_mean_nll_from_grid_minimum"] = result.mean_nll - result.mean_nll.min()
    for name, index in _DYNAMIC_INDEX.items():
        result[f"fitted_{name}"] = float(best[index])
    result["surface_type"] = f"fixed_other_three_{pair[0]}_by_{pair[1]}"
    return result


def profile_pure_dynamic_block_length_dynamic_surface(
    sessions: Iterable[PureDynamicBlockLengthSessionTrials],
    best_raw_parameters: torch.Tensor,
    registry,
    *,
    pair: tuple[str, str] = ("ah", "bh"),
    grid_points: int = 7,
    maximum_lbfgs_steps: int = 40,
    **surface_widths,
) -> pd.DataFrame:
    """Profile a dynamic pair by L-BFGS optimization of the other three values."""

    records, role = _validated(sessions, best_raw_parameters, grid_points)
    if maximum_lbfgs_steps <= 0:
        raise ValueError("maximum_lbfgs_steps must be positive")
    surface = evaluate_pure_dynamic_block_length_dynamic_surface(
        records, best_raw_parameters, registry, pair=pair, grid_points=grid_points, **surface_widths,
    )
    fixed_indices = [_DYNAMIC_INDEX[name] for name in pair]
    mask = best_raw_parameters.new_ones(5)
    mask[fixed_indices] = 0.0
    rows = []
    for point in surface.itertuples(index=False):
        fixed_raw = _raw_at_point(
            best_raw_parameters, {name: float(getattr(point, name)) for name in pair}, registry
        )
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
            decoded = decode_pure_dynamic_block_length_raw_parameters(
                profiled_raw, lapse_max=registry.lapse_max, epsilon=registry.parameter_epsilon
            ).as_tensor()
        row = {name: float(getattr(point, name)) for name in pair}
        row.update({
            "mean_nll": float(objective.loss),
            "mean_tail_probability_pre": objective.mean_tail_probability_pre,
            "split_role": role, "profile_optimizer": "torch_full_batch_lbfgs_strong_wolfe",
        })
        for index, name in enumerate(PURE_DYNAMIC_BLOCK_LENGTH_PARAMETER_ORDER):
            row[f"profiled_{name}"] = float(decoded[index])
        rows.append(row)
    result = pd.DataFrame(rows)
    result["delta_mean_nll_from_grid_minimum"] = result.mean_nll - result.mean_nll.min()
    result["surface_type"] = f"profiled_{pair[0]}_by_{pair[1]}"
    return result
