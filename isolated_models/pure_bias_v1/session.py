"""Pure_bias session evaluation and training-only pooled objective.

Same contract as every prior-only family member (``pure_wsls_v1.session``,
``extended_wsls_two_rates_v1.session``): one mouse, one non-test split role,
pooled-trial (default) or equal-session weighting, test sessions rejected.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

import torch

from m0_sensory_v1.data.task_moments import TaskMoments
from m0_sensory_v1.model.m1_session import M1SessionTrials, m1_session_trials_from_frame

from .core import BiasPredictions, evaluate_pure_bias_core_session
from .parameters import PureBiasDecodedParameters, decode_pure_bias_raw_parameters


PureBiasSplitRole = Literal["train", "validation", "test"]
PureBiasObjectiveWeighting = Literal["pooled_trials", "equal_sessions"]

__all__ = [
    "M1SessionTrials",
    "m1_session_trials_from_frame",
    "PureBiasSessionEvaluation",
    "PureBiasMouseObjectiveResult",
    "evaluate_pure_bias_session",
    "evaluate_pure_bias_mouse_objective",
]


@dataclass(frozen=True)
class PureBiasSessionEvaluation:
    mouse_id: str
    session_id: str
    split_role: PureBiasSplitRole
    negative_log_likelihood: torch.Tensor
    valid_trial_count: int
    per_trial_negative_log_likelihood: torch.Tensor
    predictions: BiasPredictions
    duration_s: torch.Tensor
    choice_long: torch.Tensor
    parameters: PureBiasDecodedParameters


@dataclass(frozen=True)
class PureBiasMouseObjectiveResult:
    mouse_id: str
    loss: torch.Tensor
    total_negative_log_likelihood: torch.Tensor
    total_valid_trial_count: int
    objective_weighting: PureBiasObjectiveWeighting
    session_evaluations: tuple[PureBiasSessionEvaluation, ...]
    parameters: PureBiasDecodedParameters


def evaluate_pure_bias_session(
    session: M1SessionTrials,
    parameters: PureBiasDecodedParameters,
    moments: TaskMoments,
    *,
    initial_pi: float = 0.5,
    log_probability_epsilon: float = 1e-12,
) -> PureBiasSessionEvaluation:
    """Evaluate one session. ``moments`` is unused (no sensory readout)."""

    core = evaluate_pure_bias_core_session(
        mouse_id=session.mouse_id,
        session_id=session.session_id,
        split_role=session.split_role,
        duration_s=session.duration_s,
        choice_long=session.choice_long,
        category_long=session.category_long,
        log_kappa=parameters.log_kappa,
        ell_short=parameters.ell_short,
        ell_long=parameters.ell_long,
        prior_long=initial_pi,
        log_probability_epsilon=log_probability_epsilon,
    )
    return PureBiasSessionEvaluation(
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


def evaluate_pure_bias_mouse_objective(
    sessions: Iterable[M1SessionTrials],
    raw_parameters: torch.Tensor,
    moments: TaskMoments,
    *,
    objective_weighting: PureBiasObjectiveWeighting = "pooled_trials",
    required_split_role: PureBiasSplitRole = "train",
    lapse_max: float = 1.0,
    parameter_epsilon: float = 1e-10,
    log_probability_epsilon: float = 1e-12,
    initial_pi: float = 0.5,
) -> PureBiasMouseObjectiveResult:
    r"""Pooled objective :math:`J=\sum_s J_s/\sum_s N_s` (or equal-session mean)."""

    records = tuple(sessions)
    if not records:
        raise ValueError("At least one Pure_bias session is required")
    if raw_parameters.shape != (3,):
        raise ValueError("Pure_bias raw_parameters must have shape (3,)")
    if objective_weighting not in {"pooled_trials", "equal_sessions"}:
        raise ValueError(f"Unknown Pure_bias objective weighting: {objective_weighting!r}")
    mouse_ids = {record.mouse_id for record in records}
    if len(mouse_ids) != 1:
        raise ValueError("A Pure_bias pooled objective may contain only one mouse")
    if any(record.split_role == "test" for record in records):
        raise ValueError("Locked test sessions cannot enter Pure_bias objective evaluation")
    if any(record.split_role != required_split_role for record in records):
        raise ValueError(f"Every Pure_bias session must have role {required_split_role!r}")

    parameters = decode_pure_bias_raw_parameters(
        raw_parameters, lapse_max=lapse_max, epsilon=parameter_epsilon
    )
    evaluations = tuple(
        evaluate_pure_bias_session(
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
        raise ValueError("Pure_bias objective contains no valid completed choices")
    if objective_weighting == "pooled_trials":
        loss = total_nll / total_valid
    else:
        if any(record.valid_trial_count == 0 for record in evaluations):
            raise ValueError("equal_sessions is undefined for a zero-valid Pure_bias session")
        counts = session_nll.new_tensor([record.valid_trial_count for record in evaluations])
        loss = torch.mean(session_nll / counts)
    if not bool(torch.isfinite(loss).detach().cpu()):
        raise FloatingPointError("Pure_bias mouse objective is nonfinite")
    return PureBiasMouseObjectiveResult(
        mouse_id=next(iter(mouse_ids)),
        loss=loss,
        total_negative_log_likelihood=total_nll,
        total_valid_trial_count=total_valid,
        objective_weighting=objective_weighting,
        session_evaluations=evaluations,
        parameters=parameters,
    )
