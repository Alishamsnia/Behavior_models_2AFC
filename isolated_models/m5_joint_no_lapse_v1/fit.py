"""Full-M5 five-block fitting without protected references.

Reused unchanged from ``m5_joint_history_v1.fit``: settings, eligibility,
tracker, and the weight block (it never changes raw coordinates). Rewritten
here, line for line from the full model except where marked:

* ``optimize_block`` / ``stationarity``: the removed lapse slot(s) are not
  free coordinates (the full model frees every raw slot when kappa is free).
* ``fit``: no references, no fallback to a donor, no "M5 <= best donor"
  assertion. The result is the lowest-NLL eligible checkpoint of the run.
"""

from dataclasses import asdict, replace
import math
from typing import Callable

import numpy as np
import torch

from m5_joint_history_v1.fit import (  # noqa: F401  (FitSettings re-exported)
    FitSettings, _Tracker, eligible, optimize_weights, simplex_projection, tail_mean,
)
from m5_joint_history_v1.parameters import BLOCK_INDICES

from .parameters import free_raw_indices, validate_raw


def check_checkpoint(objective, checkpoint):
    """Free kappa, joint mode, and exact sentinels in the removed slot(s)."""
    if checkpoint.kappa_mode != "free":
        raise ValueError("Lapse-removed M5 checkpoints use a free kappa")
    validate_raw(checkpoint.raw_tensor(), objective.settings.lapse_mode)


def block_indices(block, lapse_mode):
    free = free_raw_indices(lapse_mode)
    return tuple(i for i in BLOCK_INDICES[block] if i in free)


def optimize_block(objective, start, block, settings):
    check_checkpoint(objective, start)
    if block not in BLOCK_INDICES:
        raise ValueError(f"Unknown M5 block: {block}")
    try:
        return _optimize_block(objective, start, block, settings)
    except (FloatingPointError, RuntimeError, ValueError) as exc:
        return start, {"block": block, "iterations": 0, "events": [],
                       "termination_reason": "block_evaluation_failed",
                       "exception_message": f"{type(exc).__name__}: {exc}"}


def _optimize_block(objective, start, block, settings):
    """One conditional L-BFGS visit; retain every best valid evaluated vector."""
    component_weight = {"action": start.weights[0], "wsls": start.weights[1],
                        "dynamic": 1-sum(start.weights)}
    if block in component_weight and component_weight[block] == 0:
        return start, {"block": block, "termination_reason": "inactive_zero_weight",
                       "iterations": 0, "events": []}
    # Changed from the full model: removed lapse slots are never free.
    indices = torch.tensor(block_indices(block, objective.settings.lapse_mode), dtype=torch.long)
    raw = start.raw_tensor()
    weights = start.weight_tensor()
    cache = objective.cache(raw)
    active = block if block != "sensory" else None
    tracker = _Tracker(objective, start, settings)
    coordinates = raw[indices].clone().requires_grad_(True)
    optimizer = torch.optim.LBFGS(
        [coordinates], lr=settings.lbfgs_learning_rate, max_iter=1,
        max_eval=settings.lbfgs_max_evaluations, history_size=settings.lbfgs_history_size,
        tolerance_grad=settings.lbfgs_tolerance_grad,
        tolerance_change=settings.lbfgs_tolerance_change, line_search_fn="strong_wolfe")
    iterations, stalled = 0, 0
    anchor_loss = tracker.best_loss
    reason = "block_iteration_cap"

    def closure():
        optimizer.zero_grad()
        candidate_raw = raw.index_copy(0, indices, coordinates)
        loss, results = objective.evaluate(candidate_raw, weights, cache=cache, active=active)
        point = replace(start, raw=tuple(candidate_raw.detach().tolist()), mode="joint")
        tracker.consider_evaluated(point, loss, results, label=block+"_evaluation")
        loss.backward()
        if coordinates.grad is None or not bool(torch.isfinite(coordinates.grad).all()):
            raise FloatingPointError(f"Non-finite {block} gradient")
        return loss
    error = None
    try:
        for _ in range(getattr(settings, block+"_steps")):
            optimizer.step(closure)
            iterations += 1
            point_raw = raw.index_copy(0, indices, coordinates.detach())
            tracker.consider(replace(start, raw=tuple(point_raw.tolist()), mode="joint"),
                             cache=cache, active=active, label=block+"_fresh_step")
            restored = tracker.best.raw_tensor()[indices]
            if not torch.equal(restored, coordinates.detach()):
                with torch.no_grad():
                    coordinates.copy_(restored)
                optimizer.state.clear()
            stalled += 1
            if anchor_loss-tracker.best_loss >= settings.improvement_tolerance:
                anchor_loss, stalled = tracker.best_loss, 0
            if stalled >= settings.block_patience:
                reason = "block_nll_plateau"
                break
            closure()
            if float(coordinates.grad.abs().max()) <= settings.lbfgs_tolerance_grad:
                reason = "block_small_gradient"
                break
    except (FloatingPointError, RuntimeError, ValueError) as exc:
        reason, error = "block_evaluation_failed", f"{type(exc).__name__}: {exc}"
    return tracker.best, {"block": block, "iterations": iterations,
                          "termination_reason": reason, "exception_message": error,
                          "best_mean_nll": tracker.best_loss, "events": tracker.events}


def stationarity(objective, checkpoint):
    """Gradient over the free raw coordinates plus the projected weight gradient."""
    check_checkpoint(objective, checkpoint)
    indices = torch.tensor(free_raw_indices(objective.settings.lapse_mode), dtype=torch.long)
    stored = checkpoint.raw_tensor()
    coordinates = stored[indices].clone().requires_grad_(True)
    raw = stored.index_copy(0, indices, coordinates)
    weights = checkpoint.weight_tensor().requires_grad_(True)
    loss, _ = objective.evaluate(raw, weights, mode=checkpoint.mode)
    raw_grad, weight_grad = torch.autograd.grad(loss, (coordinates, weights), allow_unused=True)
    if raw_grad is None:
        raw_grad = torch.zeros_like(coordinates)
    if weight_grad is None:
        weight_grad = torch.zeros_like(weights)
    if not bool(torch.isfinite(raw_grad).all() & torch.isfinite(weight_grad).all()):
        raise FloatingPointError("Non-finite restored-checkpoint gradient")
    projected = weights.detach().numpy()-simplex_projection(
        weights.detach().numpy()-weight_grad.detach().numpy())
    maximum = max(float(raw_grad.abs().max()), float(np.max(np.abs(projected))))
    if not math.isfinite(maximum):
        raise FloatingPointError("Non-finite restored-checkpoint gradient")
    parameters = objective.parameters(raw)
    alpha = [float(parameters.alpha_action.detach()), float(parameters.alpha_wsls.detach())]
    return {"raw_gradient_max_abs": float(raw_grad.abs().max()),
            "weight_projected_gradient_max_abs": float(np.max(np.abs(projected))),
            "maximum": maximum,
            "alpha_saturated": [x <= 1e-10 or x >= 1-1e-10 for x in alpha]}


def fit(objective, initial, settings, *, initialize_weights=True,
        progress: Callable | None = None):
    """The full-M5 conditional pipeline, without protected references."""
    check_checkpoint(objective, initial)
    if initial.mode != "joint":
        raise ValueError("The lapse-removed joint fit starts from a joint checkpoint")
    overall, overall_loss, selected = None, math.inf, None
    visits, cycles = [], []
    working = initial

    def record(point, visit, cycle):
        nonlocal overall, overall_loss, selected
        check_checkpoint(objective, point)
        with torch.no_grad():
            loss, results = objective.evaluate(point.raw_tensor(), point.weight_tensor(), mode=point.mode)
        visit.update({"cycle": cycle, "checkpoint": point.as_dict(),
                      "fresh_mean_nll": float(loss)})
        visits.append(visit)
        if eligible(point, results, settings) and float(loss) < overall_loss:
            overall, overall_loss, selected = point, float(loss), "assembled"
        if progress is not None:
            progress({"working_checkpoint": point.as_dict(),
                      "overall_checkpoint": None if overall is None else overall.as_dict(),
                      "overall_mean_nll": overall_loss, "selected_source": selected,
                      "latest_visit": visit, "completed_cycles": list(cycles)})
        return float(loss)
    failures = []

    def safe_gradient(point, stage):
        try:
            return stationarity(objective, point)
        except (FloatingPointError, RuntimeError, ValueError) as exc:
            message = f"{type(exc).__name__}: {exc}"
            failures.append({"stage": stage, "exception_message": message})
            return {"maximum": None, "exception_message": message}

    def weight_visit(point, cycle, initial_grid=False):
        try:
            updated, visit = optimize_weights(objective, point, settings, initial_grid=initial_grid)
        except (FloatingPointError, RuntimeError, ValueError) as exc:
            updated = point
            visit = {"block": "weights", "events": [],
                     "exception_message": f"{type(exc).__name__}: {exc}"}
        value = record(updated, visit, cycle)
        if visit.get("exception_message"):
            failures.append({"stage": "weights", "exception_message": visit["exception_message"]})
        return updated, value

    termination = "maximum_cycles"
    if initialize_weights:
        working, previous = weight_visit(working, 0, initial_grid=True)
    else:
        previous = record(working, {"block": "initialization", "events": []}, 0)
    stalled, anchor = 0, previous
    for cycle in range(1, settings.maximum_cycles+1):
        if failures:
            termination = "optimization_evaluation_failed"
            break
        for block in ("sensory", "action", "wsls", "dynamic"):
            working, visit = optimize_block(objective, working, block, settings)
            current = record(working, visit, cycle)
            if visit.get("exception_message"):
                failures.append({"stage": block, "exception_message": visit["exception_message"]})
                break
        if not failures:
            working, current = weight_visit(working, cycle)
        gradient = safe_gradient(working, "cycle_stationarity")
        improvement = previous-current
        if improvement < -settings.reference_tolerance:
            raise AssertionError("Accepted M5 working NLL increased")
        stalled += 1
        if anchor-current >= settings.improvement_tolerance:
            anchor, stalled = current, 0
        cycles.append({"cycle": cycle, "mean_nll": current, "improvement": improvement,
                       "stationarity": gradient})
        previous = current
        if failures:
            termination = "optimization_evaluation_failed"
            break
        if stalled >= settings.cycle_patience:
            termination = ("converged" if gradient["maximum"] is not None
                           and gradient["maximum"] <= settings.gradient_tolerance
                           else "nll_plateau_without_stationarity")
            break
    if overall is None:
        raise RuntimeError("No eligible lapse-removed M5 checkpoint (tail policy rejected every point)")
    final_gradient = safe_gradient(working, "working_final_stationarity")
    with torch.no_grad():
        fresh, results = objective.evaluate(overall.raw_tensor(), overall.weight_tensor(), mode=overall.mode)
    selected_gradient = safe_gradient(overall, "selected_stationarity")
    if failures:
        termination = "optimization_evaluation_failed"
    working_converged = termination == "converged"
    selected_stationary = (selected_gradient["maximum"] is not None
                           and selected_gradient["maximum"] <= settings.gradient_tolerance)
    return {"result_schema_version": "m5_joint_no_lapse_fit_v1", "settings": asdict(settings),
            "optimization_policy": {
                "initialization": "once_per_window_from_four_saved_source_fits_lapse_removed",
                "initial_weight_search": "deterministic_grid_then_constrained_slsqp",
                "repeated_blocks": ["sensory", "action", "wsls", "dynamic", "weights"],
                "restart_from": "best_complete_checkpoint_in_conditional_run",
                "closing_weights_start_next_cycle": True,
                "maximum_cycles": settings.maximum_cycles,
                "early_stopping_enabled": True,
                "final_joint_optimization": False,
                "protected_references": False,
                "reference_guarantee": "none_lapse_removed_corners_do_not_reproduce_donors",
                "final_selection": "lowest_training_nll_eligible_checkpoint_of_the_joint_run"},
            "initial_checkpoint": initial.as_dict(), "best_checkpoint": overall.as_dict(),
            "working_checkpoint": working.as_dict(), "selected_source": selected,
            "recalculated_best_training_mean_nll": float(fresh),
            "converged": working_converged and selected_stationary,
            "working_run_converged": working_converged,
            "selected_checkpoint_stationary": selected_stationary,
            "selected_checkpoint_stationarity": selected_gradient,
            "termination_reason": termination, "failures": failures,
            "working_stationarity": final_gradient, "cycles": cycles, "visits": visits,
            "objective_evaluation_count": objective.evaluations,
            "training_mean_tail_probability": tail_mean(results),
            "tail_occupancy_exceeds_source_threshold": tail_mean(results) > settings.maximum_mean_tail_probability,
            "fit_eligible": eligible(overall, results, settings)}
