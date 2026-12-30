"""Causal static-prototype constant-hazard HMM evaluation for
Pure_static_block_length_v1 (no sensory evidence).

Per-trial loop identical in order and arithmetic to ``M2_hmm_static_v1``'s
own loop (``m0_sensory_v1.model.m2_session.evaluate_m2_session``) except
that the sensory readout is removed: predict from the pre-choice block
belief and M2's static prototypes by probability matching (the choice prior
itself is the non-lapse choice probability), apply the shared
category-dependent lapse, score the choice, apply M2's exact Bayesian
feedback update, then apply M1/M2's unchanged constant-hazard transition
matrix (``constant_hazard_transition_matrix``).

There is no sensory computation anywhere in this file: ``duration_s`` is
carried through for output/CSV parity but is never read, exactly as in
``action_core_v1``/``Pure_action_v1`` and ``Pure_dynamic_block_length_v1``.
``theta`` is computed once per session from the decoded ``delta0`` and never
updated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

import torch

from m0_sensory_v1.data.task_moments import TaskMoments
from m0_sensory_v1.model.bayesian import lapse_mixture
from m0_sensory_v1.model.m1_session import (
    M1SessionTrials,
    constant_hazard_transition_matrix,
    m1_session_trials_from_frame,
)

from .parameters import PureStaticBlockLengthParameters


PureStaticBlockLengthSessionTrials = M1SessionTrials
PureStaticBlockLengthSplitRole = Literal["train", "validation", "test"]
PureStaticBlockLengthObjectiveWeighting = Literal["pooled_trials", "equal_sessions"]


def pure_static_block_length_session_trials_from_frame(*args, **kwargs) -> PureStaticBlockLengthSessionTrials:
    """Use the unchanged complete-timeline session contract shared by M1-M4 and M2_hmm_static."""

    return m1_session_trials_from_frame(*args, **kwargs)


@dataclass(frozen=True)
class PureStaticBlockLengthPredictions:
    """Full-timeline choice probabilities, block beliefs, and static prototypes."""

    probability_long: torch.Tensor
    non_lapse_probability_long: torch.Tensor
    prior_long: torch.Tensor
    emission_normalizer: torch.Tensor
    pre_choice_block_probability: torch.Tensor
    post_feedback_block_probability: torch.Tensor
    subjective_prototypes: torch.Tensor
    valid_choice_mask: torch.Tensor
    feedback_update_mask: torch.Tensor
    parameters: PureStaticBlockLengthParameters


@dataclass(frozen=True)
class PureStaticBlockLengthSessionEvaluation:
    """Differentiable session choice NLL and state trajectories."""

    mouse_id: str
    session_id: str
    split_role: PureStaticBlockLengthSplitRole
    negative_log_likelihood: torch.Tensor
    valid_trial_count: int
    per_trial_negative_log_likelihood: torch.Tensor
    predictions: PureStaticBlockLengthPredictions
    duration_s: torch.Tensor
    choice_long: torch.Tensor


@dataclass(frozen=True)
class PureStaticBlockLengthMouseObjectiveResult:
    """One pooled objective built from independently reset sessions."""

    mouse_id: str
    loss: torch.Tensor
    total_negative_log_likelihood: torch.Tensor
    total_valid_trial_count: int
    objective_weighting: PureStaticBlockLengthObjectiveWeighting
    session_evaluations: tuple[PureStaticBlockLengthSessionEvaluation, ...]
    parameters: PureStaticBlockLengthParameters


def evaluate_pure_static_block_length_session(
    session: PureStaticBlockLengthSessionTrials,
    parameters: PureStaticBlockLengthParameters,
    moments: TaskMoments | None = None,
    *,
    first_long_probability: float = 0.5,
    log_probability_epsilon: float = 1e-12,
) -> PureStaticBlockLengthSessionEvaluation:
    r"""Evaluate one Pure_static_block_length session: block prior, lapse, HMM.

    Purpose
    -------
    Produce choice likelihoods and causal three-state block-belief
    trajectories for one session, static prototypes only (no learning), no
    sensory evidence.

    Mathematical definition
    -----------------------
    .. math::

       \pi_t=\xi_t^-\theta^\mathsf T,\qquad
       \epsilon_t=\ell_{\mathrm{long}}\mathbf 1(C_t=1)+\ell_{\mathrm{short}}\mathbf 1(C_t=0),

       p_t=(1-\epsilon_t)\pi_t+\epsilon_t/2,

       \xi_t^+(b)\propto\xi_t^-(b)\theta_b^{C_t}(1-\theta_b)^{1-C_t},
       \qquad \xi_{t+1}^-=\xi_t^+T(h_B,h_N),\quad h_N=h_B/2.

    Parameter interpretation
    ------------------------
    ``moments`` is accepted for call-site parity with every sibling family's
    per-session evaluator signature but is unused: this model has no sensory
    readout of any kind.

    Input units and shapes
    ----------------------
    Trial vectors have shape ``(T,)``; the belief is ``(3,)`` in ``(N,S,L)`` order.

    Returned quantities and shapes
    ------------------------------
    Returns scalar session choice NLL, trialwise probabilities, and ``(T,3)``
    pre/post block-belief trajectories.

    Constraints
    -----------
    Beliefs and emission normalizers must remain finite, positive, and
    normalized; ``theta`` stays fixed for the session.

    Numerical stability
    -------------------
    Only probabilities entering logarithms are clamped; saved probabilities
    and the shared prototype tensor are not clipped.

    Causal restrictions
    -------------------
    Only pre-choice belief predicts a choice; true labels and true run
    lengths never enter prediction. The current true category selects only
    the lapse rate, exactly as in Pure_action_v1 and every other model.

    Important edge cases
    --------------------
    Likelihood eligibility is a valid binary choice and a finite binary
    current category (duration is never read, as in Pure_action_v1).
    Omission and feedback masks are independent; missing feedback skips the
    emission update but not the transition; no transition is computed after
    trial ``T``.

    Related tests
    -------------
    ``test_prior_and_belief_equal_m2_hmm_static_for_any_sensory_values``.
    """

    del moments
    if not 0.0 < log_probability_epsilon < 0.5:
        raise ValueError("log_probability_epsilon must lie in (0,0.5)")
    transition = constant_hazard_transition_matrix(
        parameters.hazard,
        first_long_probability=first_long_probability,
    )
    theta = parameters.prototypes()
    xi_pre = parameters.ah.new_tensor([1.0, 0.0, 0.0])

    priors: list[torch.Tensor] = []
    probabilities: list[torch.Tensor] = []
    non_lapse: list[torch.Tensor] = []
    emission_normalizers: list[torch.Tensor] = []
    pre_states: list[torch.Tensor] = []
    post_states: list[torch.Tensor] = []
    valid_nll: list[torch.Tensor] = []

    valid_mask = (
        torch.isfinite(session.choice_long)
        & ((session.choice_long == 0.0) | (session.choice_long == 1.0))
        & torch.isfinite(session.category_long)
        & ((session.category_long == 0.0) | (session.category_long == 1.0))
    )
    for index in range(session.choice_long.numel()):
        if not bool(
            torch.all(torch.isfinite(xi_pre) & (xi_pre >= 0.0)).detach().cpu()
        ) or not bool(
            torch.isclose(xi_pre.sum(), xi_pre.new_tensor(1.0), atol=1e-12, rtol=0.0)
        ):
            raise FloatingPointError("Pure_static_block_length pre-choice block belief is invalid")
        pre_states.append(xi_pre)
        prior = torch.dot(xi_pre, theta)
        priors.append(prior)

        if bool(valid_mask[index].detach().cpu()):
            # Probability matching: the pre-choice block prior is itself the
            # non-lapse long-choice probability (no sensory readout).
            probability = lapse_mixture(prior, session.category_long[index], parameters)
            safe = torch.clamp(
                probability,
                min=log_probability_epsilon,
                max=1.0 - log_probability_epsilon,
            )
            observed = session.choice_long[index]
            valid_nll.append(
                -(observed * torch.log(safe) + (1.0 - observed) * torch.log1p(-safe))
            )
            probabilities.append(probability)
            non_lapse.append(prior)
        else:
            missing = prior.new_tensor(torch.nan)
            probabilities.append(missing)
            non_lapse.append(missing.clone())

        if bool(session.feedback_valid[index].detach().cpu()):
            category = session.category_long[index]
            emission = theta.pow(category) * (1.0 - theta).pow(1.0 - category)
            unnormalized = xi_pre * emission
            normalizer = unnormalized.sum()
            if not bool(torch.isfinite(normalizer) & (normalizer > 0.0)):
                raise FloatingPointError("Pure_static_block_length feedback update has invalid normalizer")
            emission_normalizers.append(normalizer)
            xi_post = unnormalized / normalizer
        else:
            emission_normalizers.append(prior.new_tensor(torch.nan))
            xi_post = xi_pre
        if not bool(
            torch.all(torch.isfinite(xi_post) & (xi_post >= 0.0)).detach().cpu()
        ) or not bool(
            torch.isclose(xi_post.sum(), xi_post.new_tensor(1.0), atol=1e-12, rtol=0.0)
        ):
            raise FloatingPointError("Pure_static_block_length post-feedback block belief is invalid")
        post_states.append(xi_post)
        if index + 1 < session.choice_long.numel():
            xi_pre = xi_post @ transition
            xi_pre = xi_pre / xi_pre.sum()

    valid_count = int(valid_mask.sum().detach().cpu())
    if valid_nll:
        valid_nll_tensor = torch.stack(valid_nll)
        total_nll = valid_nll_tensor.sum()
        per_trial_nll = torch.full(
            session.choice_long.shape, torch.nan, dtype=valid_nll_tensor.dtype,
            device=valid_nll_tensor.device,
        ).masked_scatter(valid_mask, valid_nll_tensor)
    else:
        total_nll = parameters.as_tensor().sum() * 0.0
        per_trial_nll = torch.full(
            session.choice_long.shape, torch.nan, dtype=parameters.ah.dtype, device=parameters.ah.device,
        )
    return PureStaticBlockLengthSessionEvaluation(
        mouse_id=session.mouse_id,
        session_id=session.session_id,
        split_role=session.split_role,
        negative_log_likelihood=total_nll,
        valid_trial_count=valid_count,
        per_trial_negative_log_likelihood=per_trial_nll,
        predictions=PureStaticBlockLengthPredictions(
            probability_long=torch.stack(probabilities),
            non_lapse_probability_long=torch.stack(non_lapse),
            prior_long=torch.stack(priors),
            emission_normalizer=torch.stack(emission_normalizers),
            pre_choice_block_probability=torch.stack(pre_states),
            post_feedback_block_probability=torch.stack(post_states),
            subjective_prototypes=theta,
            valid_choice_mask=valid_mask,
            feedback_update_mask=session.feedback_valid,
            parameters=parameters,
        ),
        duration_s=session.duration_s,
        choice_long=session.choice_long,
    )


def evaluate_pure_static_block_length_mouse_objective(
    sessions: Iterable[PureStaticBlockLengthSessionTrials],
    raw_parameters: torch.Tensor,
    moments: TaskMoments | None = None,
    *,
    objective_weighting: PureStaticBlockLengthObjectiveWeighting = "pooled_trials",
    required_split_role: PureStaticBlockLengthSplitRole = "train",
    lapse_max: float = 1.0,
    parameter_epsilon: float = 1e-10,
    log_probability_epsilon: float = 1e-12,
    first_long_probability: float = 0.5,
) -> PureStaticBlockLengthMouseObjectiveResult:
    r"""Evaluate the pooled four-parameter choice-only Pure_static_block_length objective.

    Purpose
    -------
    Aggregate independent reset sessions for one mouse and one non-test split.

    Mathematical definition
    -----------------------
    .. math::

       J(\widetilde\Theta)=
       \frac{\sum_d-\sum_{t\in\mathcal V_d}
       [Y_{dt}\log p_{dt}+(1-Y_{dt})\log(1-p_{dt})]}
       {\sum_d N_d}.

    Parameter interpretation
    ------------------------
    Raw coordinates decode to ``ell_short,ell_long,ah,delta0``.

    Constraints
    -----------
    Sessions share mouse and requested role; locked-test sessions are rejected.

    Causal restrictions
    -------------------
    Category emissions update future belief only; their likelihood is not
    fitted. No validation value selects checkpoints and test input cannot
    enter this objective.

    Important edge cases
    --------------------
    Zero valid choices and zero-valid equal-weight sessions are rejected.
    """

    from .parameters import decode_pure_static_block_length_raw_parameters

    records = tuple(sessions)
    if not records:
        raise ValueError("At least one Pure_static_block_length session is required")
    if raw_parameters.shape != (4,):
        raise ValueError("Pure_static_block_length raw_parameters must have shape (4,)")
    if objective_weighting not in {"pooled_trials", "equal_sessions"}:
        raise ValueError(f"Unknown Pure_static_block_length objective weighting: {objective_weighting!r}")
    mouse_ids = {record.mouse_id for record in records}
    if len(mouse_ids) != 1:
        raise ValueError("A Pure_static_block_length pooled objective may contain only one mouse")
    if any(record.split_role == "test" for record in records):
        raise ValueError("Locked test sessions cannot enter Pure_static_block_length objective evaluation")
    if any(record.split_role != required_split_role for record in records):
        raise ValueError(f"Every Pure_static_block_length session must have role {required_split_role!r}")

    parameters = decode_pure_static_block_length_raw_parameters(
        raw_parameters, lapse_max=lapse_max, epsilon=parameter_epsilon
    )
    evaluations = tuple(
        evaluate_pure_static_block_length_session(
            session, parameters, moments,
            first_long_probability=first_long_probability,
            log_probability_epsilon=log_probability_epsilon,
        )
        for session in records
    )
    session_nll = torch.stack([item.negative_log_likelihood for item in evaluations])
    total_nll = session_nll.sum()
    total_valid = sum(item.valid_trial_count for item in evaluations)
    if total_valid == 0:
        raise ValueError("Pure_static_block_length objective contains no valid completed choices")
    if objective_weighting == "pooled_trials":
        loss = total_nll / total_valid
    else:
        if any(item.valid_trial_count == 0 for item in evaluations):
            raise ValueError("equal_sessions is undefined for a zero-valid Pure_static_block_length session")
        counts = session_nll.new_tensor([item.valid_trial_count for item in evaluations])
        loss = torch.mean(session_nll / counts)
    if not bool(torch.isfinite(loss).detach().cpu()):
        raise FloatingPointError("Pure_static_block_length mouse objective is nonfinite")
    return PureStaticBlockLengthMouseObjectiveResult(
        mouse_id=next(iter(mouse_ids)),
        loss=loss,
        total_negative_log_likelihood=total_nll,
        total_valid_trial_count=total_valid,
        objective_weighting=objective_weighting,
        session_evaluations=evaluations,
        parameters=parameters,
    )
