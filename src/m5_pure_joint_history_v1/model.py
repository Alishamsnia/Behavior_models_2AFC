"""M5 causal histories with probability matching and one shared lapse pair."""

from dataclasses import dataclass

import torch

from m0_sensory_v1.model.bayesian import lapse_mixture
from m5_joint_history_v1.model import Histories, delta_history, dynamic_history, histories

from .parameters import decode, validate_weights


@dataclass(frozen=True)
class ModelSettings:
    lapse_max: float = 1.0
    parameter_epsilon: float = 1e-10
    log_probability_epsilon: float = 1e-12
    initial_pi: float = 0.5
    run_length_center: int = 23
    maximum_run_length: int = 65
    first_long_probability: float = 0.5

    def __post_init__(self):
        if self.initial_pi != 0.5 or self.first_long_probability != 0.5:
            raise ValueError("Pure M5 requires the source models' neutral resets/routing")
        if self.run_length_center <= 0 or self.maximum_run_length <= 1:
            raise ValueError("Invalid HSMM representation")
        if not 0 < self.log_probability_epsilon < 0.5:
            raise ValueError("Invalid log probability epsilon")
        if not 0 < self.lapse_max <= 1 or not self.parameter_epsilon > 0:
            raise ValueError("Invalid lapse bound or parameter epsilon")


def valid_mask(session):
    """Same likelihood gate as all three pure sources; duration is irrelevant."""
    return (torch.isfinite(session.choice_long)
            & ((session.choice_long == 0) | (session.choice_long == 1))
            & torch.isfinite(session.category_long)
            & ((session.category_long == 0) | (session.category_long == 1)))


def readout(session, parameters, weights, states, settings, *, mode="joint"):
    r"""p=(1-epsilon)*(a*rho_A+b*rho_W+(1-a-b)*rho_D)+epsilon/2.

    Histories contain no lapse adjustment. Only probabilities passed to the
    likelihood logarithms are clamped. Missing category excludes a likelihood
    term but does not suppress an otherwise valid action-history update.
    """
    validate_weights(weights)
    if mode != "joint":
        raise ValueError("Pure M5 supports only the joint-prior readout")
    prior = (weights[0]*states.action + weights[1]*states.wsls
             + (1-weights.sum())*states.dynamic)
    if not bool((torch.isfinite(prior) & (prior >= 0) & (prior <= 1)).all()):
        raise FloatingPointError("Invalid pure M5 joint prior")
    mask = valid_mask(session)
    p = torch.full_like(session.choice_long, torch.nan)
    per_trial, non_lapse = p.clone(), p.clone()
    count = int(mask.sum())
    if count:
        probability = lapse_mixture(prior[mask], session.category_long[mask], parameters)
        if not bool((torch.isfinite(probability) & (probability >= 0) & (probability <= 1)).all()):
            raise FloatingPointError("Invalid pure M5 choice probability")
        safe = probability.clamp(settings.log_probability_epsilon, 1-settings.log_probability_epsilon)
        observed = session.choice_long[mask]
        nll = -(observed*safe.log() + (1-observed)*torch.log1p(-safe))
        p = p.masked_scatter(mask, probability)
        per_trial = per_trial.masked_scatter(mask, nll)
        non_lapse = non_lapse.masked_scatter(mask, prior[mask])
        total = nll.sum()
    else:
        total = parameters.as_tensor().sum()*0 + weights.sum()*0
    return {"negative_log_likelihood": total, "valid_trial_count": count,
            "probability_long": p, "per_trial_nll": per_trial, "prior_long": prior,
            "non_lapse_probability_long": non_lapse, "valid_mask": mask, "histories": states}


class Objective:
    """Training-only pooled objective, with M5's per-visit history caching."""

    def __init__(self, sessions, settings=None):
        self.sessions = tuple(sessions)
        if not self.sessions or any(s.split_role != "train" for s in self.sessions):
            raise ValueError("Pure M5 fitting requires nonempty training-only sessions")
        if len({s.mouse_id for s in self.sessions}) != 1:
            raise ValueError("A pooled pure M5 objective requires exactly one mouse")
        if len({s.session_id for s in self.sessions}) != len(self.sessions):
            raise ValueError("Duplicate sessions in pure M5 objective")
        self.count = sum(int(valid_mask(s).sum()) for s in self.sessions)
        if not self.count:
            raise ValueError("Pure M5 objective has no valid choices/categories")
        self.settings = settings or ModelSettings()
        self.evaluations = 0

    def parameters(self, raw):
        return decode(raw, lapse_max=self.settings.lapse_max,
                      epsilon=self.settings.parameter_epsilon)

    def cache(self, raw):
        with torch.no_grad():
            p = self.parameters(raw)
            return tuple(histories(s, p, self.settings) for s in self.sessions)

    def evaluate(self, raw, weights, *, cache=None, active=None, mode="joint"):
        if cache is not None and len(cache) != len(self.sessions):
            raise ValueError("Pure M5 history cache/session mismatch")
        self.evaluations += 1
        p = self.parameters(raw)
        results = []
        for index, session in enumerate(self.sessions):
            fixed = None if cache is None else cache[index]
            state = histories(session, p, self.settings, fixed, active)
            results.append(readout(session, p, weights, state, self.settings, mode=mode))
        loss = torch.stack([r["negative_log_likelihood"] for r in results]).sum()/self.count
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Non-finite complete pure M5 training objective")
        return loss, tuple(results)
