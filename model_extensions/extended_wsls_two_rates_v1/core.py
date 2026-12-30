"""Independent no-sensory two-rate WSLS recurrence; existing core is unchanged."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from m0_sensory_v1.model.bayesian import lapse_mixture


__all__ = [
    "WslsLapseParameters",
    "WslsPredictions",
    "WslsSessionEvaluation",
    "evaluate_two_rate_wsls_session",
]


@dataclass(frozen=True)
class WslsLapseParameters:
    """Minimal duck-typed stand-in for M0's ``DecodedParameters``.

    ``lapse_mixture`` only ever reads ``.ell_long``/``.ell_short`` off its
    ``parameters`` argument (no ``isinstance`` check; confirmed by reading
    its body) -- so passing this two-field object reuses the real, tested
    lapse-mixing formula without carrying a single meaningless ``w``/``s0``/
    ``kappa`` coordinate, which do not exist in either WSLS model.
    """

    ell_short: torch.Tensor
    ell_long: torch.Tensor


@dataclass(frozen=True)
class WslsPredictions:
    """Full-timeline WSLS predictions and scalar prior trajectory."""

    probability_long: torch.Tensor
    non_lapse_probability_long: torch.Tensor
    prior_long: torch.Tensor
    post_update_prior_long: torch.Tensor
    valid_choice_mask: torch.Tensor
    feedback_update_mask: torch.Tensor


@dataclass(frozen=True)
class WslsSessionEvaluation:
    """Differentiable WSLS session choice NLL and prior trajectory."""

    mouse_id: str
    session_id: str
    split_role: str
    negative_log_likelihood: torch.Tensor
    valid_trial_count: int
    per_trial_negative_log_likelihood: torch.Tensor
    predictions: WslsPredictions
    duration_s: torch.Tensor
    choice_long: torch.Tensor


def evaluate_two_rate_wsls_session(
    *,
    mouse_id: str,
    session_id: str,
    split_role: str,
    duration_s: torch.Tensor,
    choice_long: torch.Tensor,
    category_long: torch.Tensor,
    feedback_valid: torch.Tensor,
    alpha_win: torch.Tensor,
    alpha_loss: torch.Tensor,
    ell_short: torch.Tensor,
    ell_long: torch.Tensor,
    initial_pi: float = 0.5,
    log_probability_epsilon: float = 1e-12,
) -> WslsSessionEvaluation:
    """Predict from the prior, then update toward the feedback category.

    Correct reconstructed choices use alpha_win; errors use alpha_loss.
    Duration never enters the calculation. Feedback-valid choices/categories
    must be binary; unknown outcomes are rejected rather than called losses.
    Session state resets to initial_pi on each invocation. Existing category-
    dependent lapse mixing and likelihood eligibility are preserved exactly.
    """

    if not 0.0 < log_probability_epsilon < 0.5:
        raise ValueError("log_probability_epsilon must lie in (0,0.5)")
    if not 0.0 < initial_pi < 1.0:
        raise ValueError("initial_pi must lie in (0,1)")
    shapes = {
        tuple(tensor.shape)
        for tensor in (duration_s, choice_long, category_long, feedback_valid)
    }
    if len(shapes) != 1:
        raise ValueError("WSLS session tensors must share one timeline shape")
    if choice_long.ndim != 1 or choice_long.numel() == 0:
        raise ValueError("WSLS session tensors must be one-dimensional and nonempty")

    for rate in (alpha_win, alpha_loss):
        if not torch.is_tensor(rate) or rate.ndim != 0:
            raise ValueError("Both learning rates must be scalar tensors")
        if not bool(torch.isfinite(rate)) or not 0.0 <= float(rate.detach()) <= 1.0:
            raise ValueError("Both learning rates must lie in [0,1]")

    lapse_parameters = WslsLapseParameters(ell_short=ell_short, ell_long=ell_long)
    pi_current = ell_short.new_tensor(initial_pi)

    eligible_mask = (
        torch.isfinite(choice_long)
        & ((choice_long == 0.0) | (choice_long == 1.0))
        & torch.isfinite(category_long)
        & ((category_long == 0.0) | (category_long == 1.0))
    )

    priors: list[torch.Tensor] = []
    post_update_priors: list[torch.Tensor] = []
    probabilities: list[torch.Tensor] = []
    non_lapse: list[torch.Tensor] = []
    valid_nll: list[torch.Tensor] = []

    for index in range(choice_long.numel()):
        if not bool(torch.isfinite(pi_current).detach().cpu()):
            raise FloatingPointError("WSLS prior state is non-finite")
        prior = pi_current
        priors.append(prior)

        if bool(eligible_mask[index].detach().cpu()):
            probability = lapse_mixture(prior, category_long[index], lapse_parameters)
            safe = torch.clamp(
                probability,
                min=log_probability_epsilon,
                max=1.0 - log_probability_epsilon,
            )
            observed = choice_long[index]
            valid_nll.append(
                -(observed * torch.log(safe) + (1.0 - observed) * torch.log1p(-safe))
            )
            probabilities.append(probability)
            non_lapse.append(prior.clone())
        else:
            missing = duration_s.new_tensor(torch.nan)
            probabilities.append(missing)
            non_lapse.append(missing.clone())

        if bool(feedback_valid[index].detach().cpu()):
            if not bool(eligible_mask[index].detach().cpu()):
                raise ValueError("Outcome-specific learning requires a binary choice and category on every feedback-valid trial")
            category = category_long[index]
            won = bool((choice_long[index] == category).detach().cpu())
            rate = alpha_win if won else alpha_loss
            pi_next = pi_current + rate * (category - pi_current)
        else:
            pi_next = pi_current
        post_update_priors.append(pi_next)
        pi_current = pi_next

    probability_tensor = torch.stack(probabilities)
    non_lapse_tensor = torch.stack(non_lapse)
    prior_tensor = torch.stack(priors)
    post_update_tensor = torch.stack(post_update_priors)
    valid_count = int(eligible_mask.sum().detach().cpu())
    if valid_nll:
        valid_nll_tensor = torch.stack(valid_nll)
        total_nll = valid_nll_tensor.sum()
        per_trial_nll = torch.full_like(duration_s, torch.nan).masked_scatter(
            eligible_mask, valid_nll_tensor
        )
    else:
        total_nll = ell_short * 0.0 + ell_long * 0.0
        total_nll = total_nll + alpha_win * 0.0 + alpha_loss * 0.0
        per_trial_nll = torch.full_like(duration_s, torch.nan)
    return WslsSessionEvaluation(
        mouse_id=mouse_id,
        session_id=session_id,
        split_role=split_role,
        negative_log_likelihood=total_nll,
        valid_trial_count=valid_count,
        per_trial_negative_log_likelihood=per_trial_nll,
        predictions=WslsPredictions(
            probability_long=probability_tensor,
            non_lapse_probability_long=non_lapse_tensor,
            prior_long=prior_tensor,
            post_update_prior_long=post_update_tensor,
            valid_choice_mask=eligible_mask,
            feedback_update_mask=feedback_valid,
        ),
        duration_s=duration_s,
        choice_long=choice_long,
    )
