"""Deterministic pure-prior conditional fitting with indivisible best-NLL checkpoints.

The assembled trajectory is optimized independently of protected references.
There are no random starts, penalties, automatic retries, or joint polish.
"""

from dataclasses import asdict, dataclass, replace
import math
from typing import Callable

import numpy as np
from scipy.optimize import minimize
import torch

from .parameters import BLOCK_INDICES, Checkpoint


@dataclass(frozen=True)
class FitSettings:
    """Explicit scientific policies plus the agreed pilot iteration budgets."""

    tail_policy: str
    maximum_cycles: int = 100
    weight_steps: int = 20
    lapse_steps: int = 40
    action_steps: int = 15
    wsls_steps: int = 15
    dynamic_steps: int = 40
    block_patience: int = 5
    cycle_patience: int = 3
    improvement_tolerance: float = 1e-7
    gradient_tolerance: float = 1e-5
    grid_divisions: int = 10
    lbfgs_learning_rate: float = 1.0
    lbfgs_history_size: int = 10
    lbfgs_max_evaluations: int = 20
    lbfgs_tolerance_grad: float = 1e-9
    lbfgs_tolerance_change: float = 1e-12
    weight_ftol: float = 1e-12
    maximum_mean_tail_probability: float = 0.01
    reference_tolerance: float = 1e-10

    def __post_init__(self):
        if self.tail_policy not in {"reject", "report"}:
            raise ValueError("tail_policy must explicitly be reject or report")
        integer_fields = ("maximum_cycles", "weight_steps", "lapse_steps", "action_steps",
                          "wsls_steps", "dynamic_steps", "block_patience", "cycle_patience",
                          "grid_divisions", "lbfgs_history_size", "lbfgs_max_evaluations")
        for name in integer_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("improvement_tolerance", "gradient_tolerance", "lbfgs_learning_rate",
                     "lbfgs_tolerance_grad", "lbfgs_tolerance_change", "weight_ftol",
                     "reference_tolerance"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 <= self.maximum_mean_tail_probability <= 1:
            raise ValueError("Invalid tail acceptance threshold")


def tail_mean(results):
    """Match the source statistic over all training timeline rows, not choices."""
    return float(torch.cat([r["histories"].tail.detach() for r in results]).mean())


def eligible(checkpoint, results, settings):
    dynamic_active = sum(checkpoint.weights) < 1
    return (settings.tail_policy == "report" or not dynamic_active
            or tail_mean(results) <= settings.maximum_mean_tail_probability)


def simplex_projection(x):
    """Euclidean projection onto a>=0,b>=0,a+b<=1 (stationarity only)."""
    x = np.asarray(x, dtype=float)
    positive = np.maximum(x, 0)
    if positive.sum() <= 1:
        return positive
    difference = np.clip((x[0] - x[1] + 1) / 2, 0, 1)
    return np.array([difference, 1-difference])


class _Tracker:
    def __init__(self, objective, start, settings, *, cache=None):
        self.objective, self.settings = objective, settings
        self.best = start
        with torch.no_grad():
            loss, results = objective.evaluate(start.raw_tensor(), start.weight_tensor(),
                                               cache=cache, mode=start.mode)
        self.best_loss = float(loss) if eligible(start, results, settings) else math.inf
        self.events = []

    def consider(self, checkpoint, *, cache=None, active=None, label="candidate"):
        with torch.no_grad():
            loss, results = self.objective.evaluate(
                checkpoint.raw_tensor(), checkpoint.weight_tensor(), cache=cache,
                active=active, mode=checkpoint.mode)
        return self.consider_evaluated(checkpoint, loss, results, label=label)

    def consider_evaluated(self, checkpoint, loss, results, *, label):
        """Record an already freshly evaluated candidate without replaying it."""
        value = float(loss.detach())
        accepted = eligible(checkpoint, results, self.settings)
        improved = accepted and value < self.best_loss
        if improved:
            self.best, self.best_loss = checkpoint, value
        self.events.append({"label": label, "mean_nll": value,
                            "eligible": accepted, "improved": improved,
                            "training_mean_tail_probability": tail_mean(results),
                            "checkpoint": checkpoint.as_dict()})
        return value


def _solver_weights(x):
    """Snap only solver roundoff at constraints, explicitly counted by caller.

    Larger infeasible proposals never enter the scientific likelihood. Direct
    simplex boundaries remain exact; this is not a prediction probability clamp.
    """
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all() or np.min(x) < -1e-12 or x.sum() > 1+1e-12:
        return None
    result = np.maximum(x, 0)
    if result.sum() > 1:
        result = result / result.sum()
        result[1] = 1-result[0]
    return result


def optimize_weights(objective, start, settings, *, initial_grid=False):
    """Grid only on initialization; constrained SLSQP with explicit corner checks."""
    cache = objective.cache(start.raw_tensor())
    tracker = _Tracker(objective, start, settings, cache=cache)
    start = replace(start, mode="joint")
    solver_records = []
    try:
        tracker.consider(start, cache=cache, label="weight_start")
        if initial_grid:
            n = settings.grid_divisions
            for i in range(n+1):
                for j in range(n+1-i):
                    # Use an exact complement at the diagonal to avoid sum>1 ulps.
                    b = 1-i/n if i+j == n else j/n
                    tracker.consider(replace(start, weights=(i/n, b)), cache=cache, label="initial_grid")
        raw = start.raw_tensor()
        # SLSQP optimizes over the closed triangle, including its edges.
        # Corners are evaluated explicitly; no standalone refits occur here.
        seeds = ["triangle"]
        for corner in ((1., 0.), (0., 1.), (0., 0.)):
            tracker.consider(replace(start, weights=corner), cache=cache, label="corner")
    except (FloatingPointError, RuntimeError, ValueError) as exc:
        return tracker.best, {"block": "weights", "best_mean_nll": tracker.best_loss,
                              "events": tracker.events, "solvers": solver_records,
                              "exception_message": f"{type(exc).__name__}: {exc}"}
    failure = None
    remaining_iterations = settings.weight_steps
    for solver_index, name in enumerate(seeds):
        if remaining_iterations <= 0:
            break
        # Give the main constrained solve the complete configured budget.
        allocation = max(1, remaining_iterations // (len(seeds)-solver_index))
        base = np.asarray(tracker.best.weights if math.isfinite(tracker.best_loss) else start.weights)
        constraints = [{"type": "ineq", "fun": lambda x: 1-x.sum(),
                        "jac": lambda x: np.array([-1., -1.])}]
        anchor_loss = tracker.best_loss
        stalled = 0
        iteration = 0
        snapped = 0
        def fun(x):
            nonlocal snapped
            feasible = _solver_weights(x)
            if feasible is None:
                # SLSQP may evaluate infeasible trial points. Supply a search
                # penalty, never record or return these as model checkpoints.
                negative = np.minimum(x, 0)
                excess = max(0., x.sum()-1)
                return 1e6*(1 + negative @ negative + excess**2), 2e6*(negative+excess)
            snapped += int(not np.array_equal(x, feasible))
            weights = torch.tensor(feasible, dtype=torch.float64, requires_grad=True)
            loss, results = objective.evaluate(raw, weights, cache=cache)
            point = replace(start, weights=tuple(float(v) for v in feasible))
            tracker.consider_evaluated(point, loss, results, label=name+"_evaluation")
            gradient, = torch.autograd.grad(loss, weights)
            if not bool(torch.isfinite(gradient).all()):
                raise FloatingPointError("Non-finite weight gradient")
            return float(loss.detach()), gradient.detach().numpy()
        patience_stop_requested = False
        def callback(x):
            nonlocal anchor_loss, stalled, iteration, patience_stop_requested
            iteration += 1
            stalled += 1
            if anchor_loss-tracker.best_loss >= settings.improvement_tolerance:
                anchor_loss, stalled = tracker.best_loss, 0
            if stalled >= settings.block_patience:
                patience_stop_requested = True
                raise StopIteration("weight_nll_plateau")
        solver_status = None
        try:
            result = minimize(fun, base, jac=True, method="SLSQP", bounds=((0, 1), (0, 1)),
                              constraints=constraints, callback=callback,
                              options={"maxiter": allocation, "ftol": settings.weight_ftol})
            reason = str(result.message)
            success = bool(result.success)
            solver_status = getattr(result, "status", None)
            # SLSQP status 9 is the configured iteration cap. Other unsuccessful
            # exits are solver failures and must reach the fit/window summary.
            if solver_status == 99 and patience_stop_requested:
                reason = "weight_nll_plateau"
            elif not success and solver_status != 9:
                failure = f"SLSQP failed (status={solver_status}): {reason}"
        except StopIteration:
            reason, success = "weight_nll_plateau", False
            if not patience_stop_requested:
                failure = "Unexpected StopIteration during weight optimization"
        except (FloatingPointError, RuntimeError, ValueError) as exc:
            failure = f"{type(exc).__name__}: {exc}"
            reason, success = "weight_evaluation_failed", False
        solver_records.append({"solver": name, "iterations": iteration,
                               "allocated_maximum_iterations": allocation,
                               "termination_reason": reason, "solver_success": success,
                               "solver_status": solver_status,
                               "patience_stop_requested": patience_stop_requested,
                               "roundoff_snapped_evaluations": snapped})
        remaining_iterations -= max(iteration, 1)
    if not math.isfinite(tracker.best_loss):
        raise RuntimeError("No eligible weight candidate")
    return tracker.best, {"block": "weights", "best_mean_nll": tracker.best_loss,
                          "events": tracker.events, "solvers": solver_records,
                          "exception_message": failure}


def optimize_block(objective, start, block, settings):
    """Recover setup failures before the inner visit can create its tracker."""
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
    indices = torch.tensor(BLOCK_INDICES[block], dtype=torch.long)
    raw = start.raw_tensor()
    weights = start.weight_tensor()
    cache = objective.cache(raw)
    active = block if block != "lapse" else None
    tracker = _Tracker(objective, start, settings, cache=cache)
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
        point = Checkpoint(tuple(candidate_raw.detach().tolist()), start.weights)
        tracker.consider_evaluated(point, loss, results, label=block+"_evaluation")
        loss.backward()
        if coordinates.grad is None or not bool(torch.isfinite(coordinates.grad).all()):
            raise FloatingPointError(f"Non-finite {block} gradient")
        return loss
    # A failed scientific evaluation is returned as a failed visit with the
    # last good checkpoint, never hidden as successful convergence.
    error = None
    try:
        for _ in range(getattr(settings, block+"_steps")):
            optimizer.step(closure)
            iterations += 1
            point_raw = raw.index_copy(0, indices, coordinates.detach())
            tracker.consider(Checkpoint(tuple(point_raw.tolist()), start.weights),
                             cache=cache, active=active, label=block+"_fresh_step")
            # Always begin the next actual iteration from the best complete
            # combination, clearing curvature if rollback changes coordinates.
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
            # Re-evaluate gradients at the restored point, not a line-search
            # trial, before accepting a small-gradient termination.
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
    """Raw-coordinate gradient plus direct-weight projected gradient mapping.

    The shared raw coordinates define the scale, matching existing model
    fitting. Sigmoid saturation is reported separately and cannot establish
    scientific identification of a learning rate.
    """
    raw = checkpoint.raw_tensor().requires_grad_(True)
    weights = checkpoint.weight_tensor().requires_grad_(True)
    loss, _ = objective.evaluate(raw, weights, mode=checkpoint.mode)
    raw_grad, weight_grad = torch.autograd.grad(loss, (raw, weights), allow_unused=True)
    if raw_grad is None:
        raw_grad = torch.zeros_like(raw)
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


def fit(objective, initializations, references, settings, *,
        progress: Callable | None = None):
    """Run the agreed conditional pipeline; validation/test never enter here.

    Each initialization supplies one source's lapse pair with identical donor
    history coordinates. ``references`` maps names to exact standalone corners. The
    returned lowest training-NLL checkpoint may be a reference even when the
    assembled working run has not converged. Eligibility, convergence and
    fallback selection are separate recorded properties.
    """
    if not references:
        raise ValueError("M5 fitting requires protected standalone references")
    reference_records = {}
    overall, overall_loss, selected, overall_results = None, math.inf, None, None
    for name, point in references.items():
        with torch.no_grad():
            loss, results = objective.evaluate(point.raw_tensor(), point.weight_tensor(), mode=point.mode)
        if not eligible(point, results, settings):
            raise ValueError(f"Protected reference {name} violates the selected tail policy")
        reference_records[name] = {"mean_nll": float(loss), "checkpoint": point.as_dict()}
        if float(loss) < overall_loss:
            overall, overall_loss, selected = point, float(loss), "reference:"+name
            overall_results = results
    best_reference_loss = overall_loss
    visits, cycles = [], []
    if tuple(initializations) != ("action", "wsls", "dynamic"):
        raise ValueError("Pure M5 requires three ordered source lapse initializations")
    candidates = list(initializations.values())
    history_coordinates = candidates[0].raw[2:]
    if any(p.raw[2:] != history_coordinates or p.weights != candidates[0].weights for p in candidates):
        raise ValueError("Initial lapse candidates must share history parameters and starting weights")
    working = candidates[0]
    last_verified_working, last_verified_loss = None, None
    def record(point, visit, cycle):
        nonlocal overall, overall_loss, selected, overall_results
        nonlocal last_verified_working, last_verified_loss
        try:
            with torch.no_grad():
                loss, results = objective.evaluate(point.raw_tensor(), point.weight_tensor(), mode=point.mode)
        except (FloatingPointError, RuntimeError, ValueError) as exc:
            # Preserve the attempted optimizer visit, including every evaluated
            # candidate, but never label a failed verification as a fresh score.
            visit["attempted_checkpoint"] = point.as_dict()
            point = last_verified_working if last_verified_working is not None else overall
            value = last_verified_loss if last_verified_loss is not None else overall_loss
            message = f"{type(exc).__name__}: {exc}"
            visit["fresh_evaluation_exception_message"] = message
            visit["exception_message"] = visit.get("exception_message") or message
            visit.update({"cycle": cycle, "checkpoint": point.as_dict(),
                          "fresh_mean_nll": None, "retained_mean_nll": value})
        else:
            value = float(loss)
            last_verified_working, last_verified_loss = point, value
            visit.update({"cycle": cycle, "checkpoint": point.as_dict(),
                          "fresh_mean_nll": value})
            if eligible(point, results, settings) and value < overall_loss:
                overall, overall_loss, selected = point, value, "assembled"
                overall_results = results
        visits.append(visit)
        if progress is not None:
            progress({"working_checkpoint": point.as_dict(), "overall_checkpoint": overall.as_dict(),
                      "overall_mean_nll": overall_loss, "selected_source": selected,
                      "latest_visit": visit, "completed_cycles": list(cycles)})
        return point, value
    failures = []
    def safe_gradient(point, stage):
        try:
            return stationarity(objective, point)
        except (FloatingPointError, RuntimeError, ValueError) as exc:
            message = f"{type(exc).__name__}: {exc}"
            failures.append({"stage": stage, "exception_message": message})
            return {"maximum": None, "exception_message": message}

    def weight_visit(point, cycle, initial_grid=False, lapse_source=None):
        try:
            updated, visit = optimize_weights(objective, point, settings, initial_grid=initial_grid)
        except (FloatingPointError, RuntimeError, ValueError) as exc:
            updated = point
            visit = {"block": "weights", "events": [],
                     "exception_message": f"{type(exc).__name__}: {exc}"}
        if lapse_source is not None:
            visit["initial_lapse_source"] = lapse_source
        updated, value = record(updated, visit, cycle)
        if visit.get("exception_message"):
            failures.append({"stage": "weights", "exception_message": visit["exception_message"]})
        return updated, value

    termination = "maximum_cycles"
    # Three deterministic lapse candidates, not three complete fitting runs.
    # Every search keeps all source history parameters fixed. Strict comparison
    # preserves action -> WSLS -> dynamic ordering on exact NLL ties.
    initialization_records = []
    initial, previous, selected_lapse_source = None, math.inf, None
    for name, candidate in initializations.items():
        updated, value = weight_visit(candidate, 0, initial_grid=True, lapse_source=name)
        initialization_records.append({"source": name, "starting_checkpoint": candidate.as_dict(),
                                       "checkpoint": updated.as_dict(),
                                       "mean_nll": visits[-1]["fresh_mean_nll"],
                                       "exception_message": visits[-1].get("exception_message")})
        if visits[-1]["fresh_mean_nll"] is not None and value < previous:
            initial, previous, selected_lapse_source = updated, value, name
        if failures:
            if initial is None:
                initial, previous = updated, value
            break
    working = initial
    # Candidate searches are independent: the last searched candidate need not
    # be the selected one. Failure recovery must retain the selected start.
    last_verified_working, last_verified_loss = working, previous
    stalled, anchor = 0, previous
    for cycle in range(1, settings.maximum_cycles+1):
        if failures:
            termination = "optimization_evaluation_failed"
            break
        # The preceding closing weight visit also starts this next cycle;
        # avoid duplicate weight solves at the cycle boundary.
        for block in ("lapse", "action", "wsls", "dynamic"):
            working, visit = optimize_block(objective, working, block, settings)
            working, current = record(working, visit, cycle)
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
            termination = ("converged" if gradient["maximum"] <= settings.gradient_tolerance
                           else "nll_plateau_without_stationarity")
            break
    final_gradient = safe_gradient(working, "working_final_stationarity")
    final_recalculation_passed = True
    try:
        with torch.no_grad():
            fresh, results = objective.evaluate(overall.raw_tensor(), overall.weight_tensor(), mode=overall.mode)
    except (FloatingPointError, RuntimeError, ValueError) as exc:
        failures.append({"stage": "selected_final_evaluation",
                         "exception_message": f"{type(exc).__name__}: {exc}"})
        # The stored score/results were actually evaluated at this complete
        # checkpoint earlier. The explicit flag distinguishes them from a
        # successful final recalculation; the runner publishes a failed window.
        fresh, results = overall_loss, overall_results
        final_recalculation_passed = False
    if float(fresh) > best_reference_loss+settings.reference_tolerance:
        raise AssertionError("M5 lost the protected reference guarantee")
    selected_gradient = safe_gradient(overall, "selected_stationarity")
    if failures:
        termination = "optimization_evaluation_failed"
    working_converged = termination == "converged"
    selected_stationary = (selected_gradient["maximum"] is not None
                           and selected_gradient["maximum"] <= settings.gradient_tolerance)
    return {"result_schema_version": "m5_conditional_fit_v1", "settings": asdict(settings),
            "optimization_policy": {
                "initialization": "once_per_window_from_three_saved_pure_source_fits",
                "shared_lapse_initialization": "lowest_joint_nll_after_three_initial_weight_searches",
                "initial_lapse_tie_order": ["action", "wsls", "dynamic"],
                "initial_weight_search": "deterministic_grid_then_constrained_slsqp",
                "repeated_blocks": ["lapse", "action", "wsls", "dynamic", "weights"],
                "restart_from": "best_complete_checkpoint_in_conditional_run",
                "closing_weights_start_next_cycle": True,
                "maximum_cycles": settings.maximum_cycles,
                "early_stopping_enabled": True,
                "final_joint_optimization": False,
                "final_selection": "lowest_training_nll_across_run_and_protected_references"},
            "initial_lapse_source": selected_lapse_source,
            "initial_lapse_candidates": initialization_records,
            "initial_checkpoint": initial.as_dict(), "best_checkpoint": overall.as_dict(),
            "working_checkpoint": working.as_dict(), "selected_source": selected,
            "recalculated_best_training_mean_nll": float(fresh),
            "final_training_nll_recalculation_passed": final_recalculation_passed,
            "best_reference_training_mean_nll": best_reference_loss,
            "improvement_over_best_reference": best_reference_loss-float(fresh),
            "references": reference_records, "reference_guarantee_passed": True,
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
