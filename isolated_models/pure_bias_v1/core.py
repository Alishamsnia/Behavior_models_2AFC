r"""No-sensory, no-history internal-bias evaluator.

Every valid trial uses the same non-lapse probability

.. math::

   \Lambda=\operatorname{logit}(\pi)-\log\kappa,\quad \pi=0.5,\qquad
   q=\operatorname{sigmoid}(\Lambda)=\frac{1}{1+\kappa},

read out by probability matching exactly as every prior-only model
(Pure_WSLS, Pure_action, Pure_static/dynamic) reads out its prior, then
mixed with M0's own ``lapse_mixture``:

.. math::

   \epsilon_t=\ell_{\rm long}\mathbf 1(C_t=1)+\ell_{\rm short}\mathbf 1(C_t=0),\qquad
   p_t=(1-\epsilon_t)q+\epsilon_t/2.

There is no state, so nothing is updated and nothing crosses a trial or
session boundary. Duration is never read. Likelihood eligibility, the
log-probability clamp, and the per-trial NLL are identical to the WSLS/action
cores.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from m0_sensory_v1.model.bayesian import lapse_mixture


__all__ = [
    "BiasLapseParameters",
    "BiasPredictions",
    "BiasSessionEvaluation",
    "evaluate_pure_bias_core_session",
]


@dataclass(frozen=True)
class BiasLapseParameters:
    """Duck-typed stand-in for M0's ``DecodedParameters``.

    ``lapse_mixture`` only reads ``.ell_long``/``.ell_short`` (the same
    pattern the WSLS/action cores use).
    """

    ell_short: torch.Tensor
    ell_long: torch.Tensor


@dataclass(frozen=True)
class BiasPredictions:
    """Full-timeline predictions.

    ``prior_long`` and ``post_update_prior_long`` both hold the constant
    non-lapse probability q on every trial (there is no update), so the
    column layout matches the rest of the prior-only family.
    """

    probability_long: torch.Tensor
    non_lapse_probability_long: torch.Tensor
    prior_long: torch.Tensor
    post_update_prior_long: torch.Tensor
    valid_choice_mask: torch.Tensor
    feedback_update_mask: torch.Tensor


@dataclass(frozen=True)
class BiasSessionEvaluation:
    mouse_id: str
    session_id: str
    split_role: str
    negative_log_likelihood: torch.Tensor
    valid_trial_count: int
    per_trial_negative_log_likelihood: torch.Tensor
    predictions: BiasPredictions
    duration_s: torch.Tensor
    choice_long: torch.Tensor


def evaluate_pure_bias_core_session(
    *,
    mouse_id: str,
    session_id: str,
    split_role: str,
    duration_s: torch.Tensor,
    choice_long: torch.Tensor,
    category_long: torch.Tensor,
    log_kappa: torch.Tensor,
    ell_short: torch.Tensor,
    ell_long: torch.Tensor,
    prior_long: float = 0.5,
    log_probability_epsilon: float = 1e-12,
) -> BiasSessionEvaluation:
    """Score every valid trial against the constant biased probability."""

    if not 0.0 < log_probability_epsilon < 0.5:
        raise ValueError("log_probability_epsilon must lie in (0,0.5)")
    if prior_long != 0.5:
        raise ValueError("Pure_bias uses the fixed neutral category prior 0.5")
    shapes = {tuple(tensor.shape) for tensor in (duration_s, choice_long, category_long)}
    if len(shapes) != 1:
        raise ValueError("Pure_bias session tensors must share one timeline shape")
    if choice_long.ndim != 1 or choice_long.numel() == 0:
        raise ValueError("Pure_bias session tensors must be one-dimensional and nonempty")
    if not torch.is_tensor(log_kappa) or log_kappa.ndim != 0 or not bool(torch.isfinite(log_kappa)):
        raise ValueError("log_kappa must be a finite scalar tensor")

    eligible_mask = (
        torch.isfinite(choice_long)
        & ((choice_long == 0.0) | (choice_long == 1.0))
        & torch.isfinite(category_long)
        & ((category_long == 0.0) | (category_long == 1.0))
    )

    # logit(0.5) is exactly 0, so the log-odds are -log(kappa).
    log_odds = -log_kappa
    q = torch.sigmoid(log_odds)
    n = choice_long.numel()
    q_timeline = q.expand(n)

    missing = torch.full_like(duration_s, torch.nan)
    valid_count = int(eligible_mask.sum().detach().cpu())
    if valid_count:
        category = category_long[eligible_mask]
        observed = choice_long[eligible_mask]
        probability_valid = lapse_mixture(
            q.expand(valid_count), category, BiasLapseParameters(ell_short, ell_long)
        )
        safe = torch.clamp(
            probability_valid,
            min=log_probability_epsilon,
            max=1.0 - log_probability_epsilon,
        )
        valid_nll = -(observed * torch.log(safe) + (1.0 - observed) * torch.log1p(-safe))
        total_nll = valid_nll.sum()
        probability = missing.masked_scatter(eligible_mask, probability_valid)
        non_lapse = missing.masked_scatter(eligible_mask, q.expand(valid_count))
        per_trial_nll = missing.masked_scatter(eligible_mask, valid_nll)
    else:
        total_nll = ell_short * 0.0 + ell_long * 0.0 + log_kappa * 0.0
        probability = missing.clone()
        non_lapse = missing.clone()
        per_trial_nll = missing.clone()

    return BiasSessionEvaluation(
        mouse_id=mouse_id,
        session_id=session_id,
        split_role=split_role,
        negative_log_likelihood=total_nll,
        valid_trial_count=valid_count,
        per_trial_negative_log_likelihood=per_trial_nll,
        predictions=BiasPredictions(
            probability_long=probability,
            non_lapse_probability_long=non_lapse,
            prior_long=q_timeline.clone(),
            post_update_prior_long=q_timeline.clone(),
            valid_choice_mask=eligible_mask,
            feedback_update_mask=torch.zeros_like(eligible_mask),
        ),
        duration_s=duration_s,
        choice_long=choice_long,
    )
