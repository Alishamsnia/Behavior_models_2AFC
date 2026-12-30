"""Causal M5 histories, shared Bayesian readout, and full training likelihood."""

from dataclasses import dataclass, replace

import torch

from m0_sensory_v1.model.bayesian import lapse_mixture
from m0_sensory_v1.model.capped_tail_hsmm import (
    block_marginal, capped_tail_hazard, capped_tail_hsmm_transition,
    feedback_update, initialize_capped_tail_state,
)
from m0_sensory_v1.model.m1_bayesian import m1_bayesian_choice_probability

from .parameters import decode, validate_weights, validate_kappa_mode, raw_for_kappa_mode


@dataclass(frozen=True)
class ModelSettings:
    """Numerical/state settings copied from the matched source registries."""

    lapse_max: float = 1.0
    parameter_epsilon: float = 1e-10
    prior_probability_epsilon: float = 1e-10
    log_probability_epsilon: float = 1e-12
    quadratic_tolerance: float = 1e-12
    discriminant_tolerance: float = 1e-12
    initial_pi: float = 0.5
    run_length_center: int = 23
    maximum_run_length: int = 65
    first_long_probability: float = 0.5
    kappa_mode: str = "free"

    def __post_init__(self):
        validate_kappa_mode(self.kappa_mode)
        if self.initial_pi != 0.5 or self.first_long_probability != 0.5:
            raise ValueError("M5 must match the source models' neutral resets/routing")
        if self.run_length_center <= 0 or self.maximum_run_length <= 1:
            raise ValueError("Invalid HSMM representation")
        if not 0 < self.log_probability_epsilon < 0.5:
            raise ValueError("Invalid log probability epsilon")


@dataclass(frozen=True)
class Histories:
    """Pre-choice states and numerical diagnostics for one full timeline."""

    action: torch.Tensor
    wsls: torch.Tensor
    dynamic: torch.Tensor
    tail: torch.Tensor
    normalization_error: torch.Tensor


def valid_mask(session):
    """Match the standalone models' duration-and-choice likelihood mask."""
    return (torch.isfinite(session.duration_s) & (session.duration_s > 0)
            & torch.isfinite(session.choice_long)
            & ((session.choice_long == 0) | (session.choice_long == 1)))


def delta_history(session, alpha, *, driver, initial_pi=0.5):
    r"""Replay one history from session start, predicting before updating.

    .. math:: \rho_{t+1}=\rho_t+\alpha(U_t-\rho_t).

    Action updates require a valid recorded choice, independently of duration
    and feedback. WSLS updates require valid category feedback. Gaps preserve
    the state exactly; no fictitious decay is applied.
    """
    if driver == "action":
        signal = session.choice_long
        gate = torch.isfinite(signal) & ((signal == 0) | (signal == 1))
    elif driver == "wsls":
        signal, gate = session.category_long, session.feedback_valid
    else:
        raise ValueError("Unknown delta-history driver")
    current = alpha.new_tensor(initial_pi)
    values = []
    for index in range(signal.numel()):
        values.append(current)
        if bool(gate[index]):
            current = current + alpha * (signal[index] - current)
    return torch.stack(values)


def dynamic_history(session, parameters, settings):
    """Replay the unchanged static-prototype capped-tail HSMM equations.

    Feedback updates follow prediction. Missing feedback skips emission but
    not elapsed-trial transition. Neutral is not re-entered; survival at the
    final run-length bin remains there. No true block labels are consumed.
    """
    run_lengths = torch.arange(1, settings.maximum_run_length + 1,
                               dtype=parameters.ah.dtype, device=parameters.ah.device)
    hazard = capped_tail_hazard(parameters.ah, parameters.bh, run_lengths,
                                center=settings.run_length_center)
    theta = torch.stack((parameters.ah.new_tensor(0.5),
                         torch.sigmoid(-parameters.delta0), torch.sigmoid(parameters.delta0)))
    state = initialize_capped_tail_state(parameters.ah, settings.maximum_run_length)
    priors, tails, errors = [], [], []
    for index in range(session.duration_s.numel()):
        error = (state.sum() - 1).abs()
        if not bool(torch.isfinite(state).all() & (state >= 0).all() & (error <= 1e-12)):
            raise FloatingPointError("Invalid M5 dynamic probability state")
        priors.append(torch.dot(block_marginal(state), theta))
        tails.append(state[:, -1].sum())
        errors.append(error)
        if bool(session.feedback_valid[index]):
            category = session.category_long[index]
            emission = theta.pow(category) * (1 - theta).pow(1 - category)
            state, _ = feedback_update(state, emission)
        post_error = (state.sum()-1).abs()
        if not bool(torch.isfinite(state).all() & (state >= 0).all() & (post_error <= 1e-12)):
            raise FloatingPointError("Invalid M5 post-feedback probability state")
        errors[-1] = torch.maximum(errors[-1], post_error)
        if index + 1 < session.duration_s.numel():
            state = capped_tail_hsmm_transition(
                state, hazard, first_long_probability=settings.first_long_probability)
            transition_error = (state.sum()-1).abs()
            if not bool(torch.isfinite(state).all() & (state >= 0).all() & (transition_error <= 1e-12)):
                raise FloatingPointError("Invalid M5 transition probability normalization")
            errors[-1] = torch.maximum(errors[-1], transition_error)
            state = state / state.sum()
    return torch.stack(priors), torch.stack(tails), torch.stack(errors)


def histories(session, parameters, settings, fixed=None, active=None):
    """Reuse only histories known to be fixed for the current block visit.

    The caller creates a new detached cache for each block visit. An active
    history is always replayed under its candidate parameters, preserving its
    complete autograd graph. Caches never cross sessions or block visits.
    """
    action = (fixed.action if fixed is not None and active != "action" else
              delta_history(session, parameters.alpha_action, driver="action",
                            initial_pi=settings.initial_pi))
    wsls = (fixed.wsls if fixed is not None and active != "wsls" else
            delta_history(session, parameters.alpha_wsls, driver="wsls",
                          initial_pi=settings.initial_pi))
    if fixed is not None and active != "dynamic":
        dynamic, tail, error = fixed.dynamic, fixed.tail, fixed.normalization_error
    else:
        dynamic, tail, error = dynamic_history(session, parameters, settings)
    return Histories(action, wsls, dynamic, tail, error)


def readout(session, parameters, weights, states, moments, settings, *, mode="joint"):
    r"""Combine priors, integrate the full quadratic region, and score choices.

    .. math:: p_t=(1-\epsilon_t)B(s_t,a\rho^A_t+b\rho^W_t+c\rho^D_t)+\epsilon_t/2.

    Only likelihood-eligible rows enter the sensory graph. Diagnostic p is
    unclamped; only the argument supplied to logarithms is clamped. The
    explicit sensory-only reference uses exactly rho=0.5.
    """
    if getattr(settings, "kappa_mode", "free") == "fixed_one":
        if not bool(parameters.common.kappa == 1):
            raise ValueError("fixed_one readout requires kappa exactly equal to 1")
        # The direct differentiable readout must obey the same constraint as
        # Objective: a neutral donor tensor is a constant, not a free bias.
        parameters = replace(parameters, common=replace(
            parameters.common, kappa=parameters.common.kappa.detach()))
    validate_weights(weights)
    if mode not in {"joint", "sensory_only"}:
        raise ValueError("Unknown M5 reference mode")
    prior = (weights[0] * states.action + weights[1] * states.wsls
             + (1 - weights.sum()) * states.dynamic)
    if mode == "sensory_only":
        prior = torch.full_like(prior, 0.5)
    mask = valid_mask(session)
    # A scored category is required by the unchanged category-specific lapse.
    categories = session.category_long[mask]
    if not bool((torch.isfinite(categories) & ((categories == 0) | (categories == 1))).all()):
        raise ValueError("Scored M5 trials require binary categories for lapse selection")
    count = int(mask.sum())
    p = torch.full_like(session.duration_s, torch.nan)
    per_trial = p.clone()
    lower, upper, sensory_sd, non_lapse = (p.clone() for _ in range(4))
    regimes = ["not_evaluated_invalid_choice"] * p.numel()
    if count:
        result = m1_bayesian_choice_probability(
            session.duration_s[mask], parameters.common, moments, prior[mask],
            prior_probability_epsilon=settings.prior_probability_epsilon,
            quadratic_tolerance=settings.quadratic_tolerance,
            discriminant_tolerance=settings.discriminant_tolerance)
        probability = lapse_mixture(result.probability_long, categories, parameters.common)
        if not bool((torch.isfinite(probability) & (probability >= 0) & (probability <= 1)).all()):
            raise FloatingPointError("Invalid M5 choice probability")
        safe = probability.clamp(settings.log_probability_epsilon, 1-settings.log_probability_epsilon)
        observed = session.choice_long[mask]
        nll = -(observed * safe.log() + (1-observed) * torch.log1p(-safe))
        p = p.masked_scatter(mask, probability)
        per_trial = per_trial.masked_scatter(mask, nll)
        non_lapse = non_lapse.masked_scatter(mask, result.probability_long)
        lower = lower.masked_scatter(mask, result.decision_region.lower_boundary_s.expand_as(probability))
        upper = upper.masked_scatter(mask, result.decision_region.upper_boundary_s.expand_as(probability))
        sensory_sd = sensory_sd.masked_scatter(mask, result.sensory_sd_s)
        active_regimes = result.decision_region.regime
        if isinstance(active_regimes, str):
            active_regimes = [active_regimes] * count
        for index, regime in zip(mask.nonzero().flatten().tolist(), active_regimes, strict=True):
            regimes[index] = regime
        total = nll.sum()
    else:
        total = parameters.as_tensor().sum() * 0 + weights.sum() * 0
    return {"negative_log_likelihood": total, "valid_trial_count": count,
            "probability_long": p, "per_trial_nll": per_trial, "prior_long": prior,
            "non_lapse_probability_long": non_lapse, "lower_boundary_s": lower,
            "upper_boundary_s": upper, "sensory_sd_s": sensory_sd,
            "decision_regime": regimes, "valid_mask": mask, "histories": states}


class Objective:
    """Training-only pooled objective with an explicit per-block fixed cache."""

    def __init__(self, sessions, moments, settings=None, *, required_role="train"):
        self.sessions = tuple(sessions)
        if not self.sessions or any(s.split_role != required_role for s in self.sessions):
            raise ValueError("M5 objective requires nonempty sessions of the declared role")
        if required_role not in {"train", "validation"}:
            raise ValueError("Test sessions cannot enter a fitting objective")
        if len({s.mouse_id for s in self.sessions}) != 1:
            raise ValueError("A pooled M5 objective requires exactly one mouse")
        if len({s.session_id for s in self.sessions}) != len(self.sessions):
            raise ValueError("Duplicate sessions in M5 objective")
        self.count = sum(int(valid_mask(s).sum()) for s in self.sessions)
        if not self.count:
            raise ValueError("M5 objective has no valid choices")
        self.moments, self.settings = moments, settings or ModelSettings()
        self.evaluations = 0

    def parameters(self, raw):
        raw = raw_for_kappa_mode(raw, getattr(self.settings, "kappa_mode", "free"))
        return decode(raw, lapse_max=self.settings.lapse_max,
                      epsilon=self.settings.parameter_epsilon)

    def cache(self, raw):
        """Build new fixed states under no_grad for one block visit."""
        with torch.no_grad():
            p = self.parameters(raw)
            return tuple(histories(s, p, self.settings) for s in self.sessions)

    def evaluate(self, raw, weights, *, cache=None, active=None, mode="joint"):
        if cache is not None and len(cache) != len(self.sessions):
            raise ValueError("M5 history cache/session mismatch")
        self.evaluations += 1
        p = self.parameters(raw)
        results = []
        for index, session in enumerate(self.sessions):
            fixed = None if cache is None else cache[index]
            state = histories(session, p, self.settings, fixed, active)
            results.append(readout(session, p, weights, state, self.moments, self.settings, mode=mode))
        loss = torch.stack([r["negative_log_likelihood"] for r in results]).sum() / self.count
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Non-finite complete M5 training objective")
        return loss, tuple(results)
