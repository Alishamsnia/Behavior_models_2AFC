"""Two-rate WSLS session evaluation and training-only pooled objective."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

import torch

from m0_sensory_v1.data.task_moments import TaskMoments
from m0_sensory_v1.model.m1_session import M1SessionTrials, m1_session_trials_from_frame
from .core import WslsPredictions, evaluate_two_rate_wsls_session

from .parameters import (
    ExtendedWslsTwoRatesDecodedParameters,
    decode_extended_wsls_two_rates_raw_parameters,
)


ExtendedWslsTwoRatesSplitRole = Literal["train", "validation", "test"]
ExtendedWslsTwoRatesObjectiveWeighting = Literal["pooled_trials", "equal_sessions"]

__all__ = [
    "M1SessionTrials",
    "m1_session_trials_from_frame",
    "ExtendedWslsTwoRatesSessionEvaluation",
    "ExtendedWslsTwoRatesMouseObjectiveResult",
    "evaluate_extended_wsls_two_rates_session",
    "evaluate_extended_wsls_two_rates_mouse_objective",
]


@dataclass(frozen=True)
class ExtendedWslsTwoRatesSessionEvaluation:
    """Differentiable Extended_WSLS_two_rates session choice NLL and prior trajectory."""

    mouse_id: str
    session_id: str
    split_role: ExtendedWslsTwoRatesSplitRole
    negative_log_likelihood: torch.Tensor
    valid_trial_count: int
    per_trial_negative_log_likelihood: torch.Tensor
    predictions: WslsPredictions
    duration_s: torch.Tensor
    choice_long: torch.Tensor
    parameters: ExtendedWslsTwoRatesDecodedParameters


@dataclass(frozen=True)
class ExtendedWslsTwoRatesMouseObjectiveResult:
    """One pooled Extended_WSLS_two_rates objective built from independently reset sessions."""

    mouse_id: str
    loss: torch.Tensor
    total_negative_log_likelihood: torch.Tensor
    total_valid_trial_count: int
    objective_weighting: ExtendedWslsTwoRatesObjectiveWeighting
    session_evaluations: tuple[ExtendedWslsTwoRatesSessionEvaluation, ...]
    parameters: ExtendedWslsTwoRatesDecodedParameters


def evaluate_extended_wsls_two_rates_session(
    session: M1SessionTrials,
    parameters: ExtendedWslsTwoRatesDecodedParameters,
    moments: TaskMoments,
    *,
    initial_pi: float = 0.5,
    log_probability_epsilon: float = 1e-12,
) -> ExtendedWslsTwoRatesSessionEvaluation:
    r"""Evaluate one Extended_WSLS_two_rates session via the shared no-sensory-evidence core.

    Purpose
    -------
    Delegate the entire predict/update/mask/likelihood computation to
    :func:`wsls_core_v1.evaluate_wsls_session` with the fitted
    ``alpha_win`` and ``alpha_loss``.

    Parameter interpretation
    ------------------------
    ``moments`` is accepted for call-site parity with every sibling
    family's per-session evaluator signature but is unused: this model has
    no sensory readout of any kind.

    Related tests
    -------------
    ``test_extended_wsls_two_rates_session_matches_previous_category_exactly``.
    """

    core = evaluate_two_rate_wsls_session(
        mouse_id=session.mouse_id,
        session_id=session.session_id,
        split_role=session.split_role,
        duration_s=session.duration_s,
        choice_long=session.choice_long,
        category_long=session.category_long,
        feedback_valid=session.feedback_valid,
        alpha_win=parameters.alpha_win,
        alpha_loss=parameters.alpha_loss,
        ell_short=parameters.ell_short,
        ell_long=parameters.ell_long,
        initial_pi=initial_pi,
        log_probability_epsilon=log_probability_epsilon,
    )
    return ExtendedWslsTwoRatesSessionEvaluation(
        mouse_id=core.mouse_id,
        session_id=core.session_id,
        split_role=core.split_role,
        negative_log_likelihood=core.negative_log_likelihood,
        valid_trial_count=core.valid_trial_count,
        per_trial_negative_log_likelihood=core.per_trial_negative_log_likelihood,
        predictions=core.predictions,
        duration_s=core.duration_s,
        choice_long=core.choice_long,
        parameters=parameters,
    )


def evaluate_extended_wsls_two_rates_mouse_objective(
    sessions: Iterable[M1SessionTrials],
    raw_parameters: torch.Tensor,
    moments: TaskMoments,
    *,
    objective_weighting: ExtendedWslsTwoRatesObjectiveWeighting = "pooled_trials",
    required_split_role: ExtendedWslsTwoRatesSplitRole = "train",
    lapse_max: float = 1.0,
    parameter_epsilon: float = 1e-10,
    log_probability_epsilon: float = 1e-12,
    initial_pi: float = 0.5,
) -> ExtendedWslsTwoRatesMouseObjectiveResult:
    r"""Evaluate Extended_WSLS_two_rates's full-batch pooled choice objective.

    Purpose
    -------
    Decode one four-parameter mouse vector and independently rebuild the
    scalar prior trajectory for every supplied session before returning one
    loss.

    Mathematical definition
    -----------------------
    .. math::

       J=\frac{\sum_s J_s}{\sum_s N_s},

    with the same optional equal-session sensitivity objective as every
    other family in this repository.

    Constraints
    -----------
    Sessions belong to one mouse and the requested non-test split. Test
    input is always rejected.

    Related tests
    -------------
    ``test_extended_wsls_two_rates_pooled_objective_autograd_and_session_order_invariance``.
    """

    records = tuple(sessions)
    if not records:
        raise ValueError("At least one Extended_WSLS_two_rates session is required")
    if raw_parameters.shape != (4,):
        raise ValueError("Extended_WSLS_two_rates raw_parameters must have shape (4,)")
    if objective_weighting not in {"pooled_trials", "equal_sessions"}:
        raise ValueError(f"Unknown Extended_WSLS_two_rates objective weighting: {objective_weighting!r}")
    mouse_ids = {record.mouse_id for record in records}
    if len(mouse_ids) != 1:
        raise ValueError("An Extended_WSLS_two_rates pooled objective may contain only one mouse")
    if any(record.split_role == "test" for record in records):
        raise ValueError("Locked test sessions cannot enter Extended_WSLS_two_rates objective evaluation")
    if any(record.split_role != required_split_role for record in records):
        raise ValueError(f"Every Extended_WSLS_two_rates session must have role {required_split_role!r}")

    parameters = decode_extended_wsls_two_rates_raw_parameters(
        raw_parameters, lapse_max=lapse_max, epsilon=parameter_epsilon
    )
    evaluations = tuple(
        evaluate_extended_wsls_two_rates_session(
            session, parameters, moments,
            initial_pi=initial_pi,
            log_probability_epsilon=log_probability_epsilon,
        )
        for session in records
    )
    session_nll = torch.stack([record.negative_log_likelihood for record in evaluations])
    total_nll = session_nll.sum()
    total_valid = sum(record.valid_trial_count for record in evaluations)
    if total_valid == 0:
        raise ValueError("Extended_WSLS_two_rates objective contains no valid completed choices")
    if objective_weighting == "pooled_trials":
        loss = total_nll / total_valid
    else:
        if any(record.valid_trial_count == 0 for record in evaluations):
            raise ValueError("equal_sessions is undefined for a zero-valid Extended_WSLS_two_rates session")
        counts = session_nll.new_tensor([record.valid_trial_count for record in evaluations])
        loss = torch.mean(session_nll / counts)
    if not bool(torch.isfinite(loss).detach().cpu()):
        raise FloatingPointError("Extended_WSLS_two_rates mouse objective is nonfinite")
    return ExtendedWslsTwoRatesMouseObjectiveResult(
        mouse_id=next(iter(mouse_ids)),
        loss=loss,
        total_negative_log_likelihood=total_nll,
        total_valid_trial_count=total_valid,
        objective_weighting=objective_weighting,
        session_evaluations=evaluations,
        parameters=parameters,
    )
