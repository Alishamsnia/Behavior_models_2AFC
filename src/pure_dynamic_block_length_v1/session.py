"""Causal static-prototype duration-dependent-hazard HSMM evaluation for
Pure_dynamic_block_length_v1 (no sensory evidence).

Independent, freshly-authored per-trial loop, identical in order to
``M2_dynamic_block_length_v1``'s own loop except that the sensory readout is
removed: predict from the joint ``(3,Rmax)`` block/run-length belief and M2's
static prototypes by probability matching (the choice prior itself is the
non-lapse choice probability), apply the shared category-dependent lapse,
score the choice, apply M2's exact Bayesian feedback update generalized to
the joint state, then apply the shared capped-tail HSMM transition.

There is no sensory computation anywhere in this file: ``duration_s`` is
carried through for output/CSV parity but is never read, exactly as in
``action_core_v1``/``Pure_action_v1``. ``theta`` is computed once per session
from the decoded ``delta0`` and never updated. This module does not import
anything from ``m4_hsmm_delta_v1``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

import torch

from m0_sensory_v1.data.task_moments import TaskMoments
from m0_sensory_v1.model.bayesian import lapse_mixture
from m0_sensory_v1.model.capped_tail_hsmm import (
    block_marginal,
    capped_tail_hsmm_transition,
    feedback_update,
    initialize_capped_tail_state,
    run_length_marginal,
)
from m0_sensory_v1.model.m1_session import M1SessionTrials, m1_session_trials_from_frame

from .parameters import PureDynamicBlockLengthParameters


PureDynamicBlockLengthSessionTrials = M1SessionTrials
PureDynamicBlockLengthSplitRole = Literal["train", "validation", "test"]
PureDynamicBlockLengthObjectiveWeighting = Literal["pooled_trials", "equal_sessions"]


def pure_dynamic_block_length_session_trials_from_frame(*args, **kwargs) -> PureDynamicBlockLengthSessionTrials:
    """Use the unchanged complete-timeline session contract shared M1-M4 all reuse."""

    return m1_session_trials_from_frame(*args, **kwargs)


@dataclass(frozen=True)
class PureDynamicBlockLengthPredictions:
    """Causal choice, block/run-length-belief, and duration-diagnostic trajectory."""

    probability_long: torch.Tensor
    non_lapse_probability_long: torch.Tensor
    prior_long: torch.Tensor
    emission_normalizer: torch.Tensor
    pre_choice_block_probability: torch.Tensor
    post_feedback_block_probability: torch.Tensor
    pre_choice_run_length_probability: torch.Tensor
    post_feedback_run_length_probability: torch.Tensor
    subjective_prototypes: torch.Tensor
    expected_run_length_pre: torch.Tensor
    expected_run_length_post: torch.Tensor
    map_run_length_pre: torch.Tensor
    map_run_length_post: torch.Tensor
    run_length_entropy_pre: torch.Tensor
    run_length_entropy_post: torch.Tensor
    expected_hazard_pre: torch.Tensor
    expected_hazard_post: torch.Tensor
    hazard_at_map_run_length_pre: torch.Tensor
    total_switch_mass_post: torch.Tensor
    total_survival_mass_post: torch.Tensor
    block_specific_switch_mass_post: torch.Tensor
    tail_probability_pre: torch.Tensor
    tail_probability_post: torch.Tensor
    maximum_reachable_run_length: torch.Tensor
    pre_state_normalization_error: torch.Tensor
    post_state_normalization_error: torch.Tensor
    transition_normalization_error: torch.Tensor
    unreachable_support_mass_pre: torch.Tensor
    unreachable_support_mass_post: torch.Tensor
    hazard_by_run_length: torch.Tensor
    neutral_hazard_by_run_length: torch.Tensor
    valid_choice_mask: torch.Tensor
    feedback_update_mask: torch.Tensor
    parameters: PureDynamicBlockLengthParameters


@dataclass(frozen=True)
class PureDynamicBlockLengthSessionEvaluation:
    mouse_id: str
    session_id: str
    split_role: PureDynamicBlockLengthSplitRole
    negative_log_likelihood: torch.Tensor
    valid_trial_count: int
    feedback_trial_count: int
    timeline_trial_count: int
    tail_probability_sum: float
    mean_tail_probability_pre: float
    maximum_tail_probability_pre: float
    per_trial_negative_log_likelihood: torch.Tensor
    predictions: PureDynamicBlockLengthPredictions
    duration_s: torch.Tensor
    choice_long: torch.Tensor


@dataclass(frozen=True)
class PureDynamicBlockLengthMouseObjectiveResult:
    mouse_id: str
    loss: torch.Tensor
    total_negative_log_likelihood: torch.Tensor
    total_valid_trial_count: int
    total_feedback_trial_count: int
    total_timeline_trial_count: int
    tail_probability_sum: float
    mean_tail_probability_pre: float
    maximum_tail_probability_pre: float
    objective_weighting: PureDynamicBlockLengthObjectiveWeighting
    session_evaluations: tuple[PureDynamicBlockLengthSessionEvaluation, ...]
    parameters: PureDynamicBlockLengthParameters


def evaluate_pure_dynamic_block_length_session(
    session: PureDynamicBlockLengthSessionTrials,
    parameters: PureDynamicBlockLengthParameters,
    moments: TaskMoments | None = None,
    *,
    run_length_center: int = 23,
    maximum_run_length: int = 65,
    first_long_probability: float = 0.5,
    log_probability_epsilon: float = 1e-12,
) -> PureDynamicBlockLengthSessionEvaluation:
    r"""Evaluate one Pure_dynamic_block_length session: block prior, lapse, HSMM.

    Purpose
    -------
    Produce choice likelihoods and causal joint block/run-length trajectories
    for one session, static prototypes only (no learning), no sensory
    evidence.

    Mathematical definition
    -----------------------
    .. math::

       \pi_t=\sum_z b_t(z)\theta_z,\qquad
       \epsilon_t=\ell_{\mathrm{long}}\mathbf 1(C_t=1)+\ell_{\mathrm{short}}\mathbf 1(C_t=0),

       p_t=(1-\epsilon_t)\pi_t+\epsilon_t/2,\qquad
       NLL_s=-\sum_{t\in V_s}\log p(y_t).

    Belief follows emission conditioning on M2's static ``theta``, then the
    shared capped-tail HSMM kernel.

    Parameter interpretation
    ------------------------
    ``moments`` is accepted for call-site parity with every sibling family's
    per-session evaluator signature but is unused: this model has no sensory
    readout of any kind.

    Input units and shapes
    ----------------------
    Trial vectors have shape ``(T,)``; the state is ``(3,Rmax)``.

    Returned quantities and shapes
    ------------------------------
    Returns scalar NLL and trialwise tensors whose leading dimension is ``T``.

    Constraints
    -----------
    All probability states normalize; ``theta`` stays fixed for the session.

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
    ``test_prior_matches_m2_dynamic_block_length_prior`` and
    ``test_exact_bh_zero_reproduces_constant_hazard_beyond_cap``.
    """

    del moments
    if run_length_center <= 0:
        raise ValueError("run_length_center must be positive")
    if maximum_run_length <= 1:
        raise ValueError("maximum_run_length must exceed one")
    if not 0.0 < log_probability_epsilon < 0.5:
        raise ValueError("log_probability_epsilon must lie in (0,0.5)")

    run_lengths = torch.arange(
        1, maximum_run_length + 1, dtype=parameters.ah.dtype, device=parameters.ah.device
    )
    biased_hazard = parameters.hazard(run_lengths, center=run_length_center)
    state_hazard = torch.stack((biased_hazard / 2.0, biased_hazard, biased_hazard), dim=0)
    xi_pre = initialize_capped_tail_state(parameters.ah, maximum_run_length)
    theta = parameters.prototypes()

    values: dict[str, list[torch.Tensor]] = {
        name: [] for name in (
            "prior", "probability", "non_lapse", "normalizer", "pre_block", "post_block",
            "pre_run", "post_run", "expected_run", "expected_run_post", "map_run",
            "map_run_post", "entropy", "entropy_post", "expected_hazard",
            "expected_hazard_post", "hazard_at_map", "switch_mass", "survival_mass",
            "block_switch_mass", "tail", "tail_post", "max_reachable",
            "pre_norm_error", "post_norm_error", "transition_norm_error",
            "unreachable_pre", "unreachable_post",
        )
    }
    valid_nll: list[torch.Tensor] = []
    valid_mask = (
        torch.isfinite(session.choice_long)
        & ((session.choice_long == 0) | (session.choice_long == 1))
        & torch.isfinite(session.category_long)
        & ((session.category_long == 0) | (session.category_long == 1))
    )

    for index in range(session.choice_long.numel()):
        if not bool(torch.all(torch.isfinite(xi_pre) & (xi_pre >= 0))):
            raise FloatingPointError("Pure_dynamic_block_length pre-choice joint belief is invalid")
        if not bool(torch.isclose(xi_pre.sum(), xi_pre.new_tensor(1.0), atol=1e-12, rtol=0)):
            raise FloatingPointError("Pure_dynamic_block_length pre-choice joint belief is not normalized")

        block_pre = block_marginal(xi_pre)
        run_pre = run_length_marginal(xi_pre)
        prior = torch.dot(block_pre, theta)
        values["pre_block"].append(block_pre)
        values["pre_run"].append(run_pre)
        values["prior"].append(prior)
        values["expected_run"].append(torch.dot(run_pre, run_lengths))
        values["expected_hazard"].append(torch.sum(xi_pre * state_hazard))
        values["tail"].append(run_pre[-1])
        map_index_pre = torch.argmax(run_pre)
        values["map_run"].append(run_lengths[map_index_pre])
        values["entropy"].append(-torch.xlogy(run_pre, run_pre).sum())
        map_run_mass = run_pre[map_index_pre]
        values["hazard_at_map"].append(
            torch.sum(xi_pre[:, map_index_pre] * state_hazard[:, map_index_pre]) / map_run_mass
        )
        reachable = min(index + 1, maximum_run_length)
        values["max_reachable"].append(run_lengths.new_tensor(float(reachable)))
        values["pre_norm_error"].append(torch.abs(xi_pre.sum() - xi_pre.new_tensor(1.0)))
        unreachable_pre = xi_pre[:, reachable:].sum()
        values["unreachable_pre"].append(unreachable_pre)
        if not bool(unreachable_pre <= xi_pre.new_tensor(1e-12)):
            raise FloatingPointError("Pure_dynamic_block_length pre-choice state has unreachable run-length mass")

        if bool(valid_mask[index]):
            # Probability matching: the pre-choice block prior is itself the
            # non-lapse long-choice probability (no sensory readout).
            probability = lapse_mixture(prior, session.category_long[index], parameters)
            safe = torch.clamp(probability, min=log_probability_epsilon, max=1 - log_probability_epsilon)
            observed = session.choice_long[index]
            valid_nll.append(-(observed * torch.log(safe) + (1 - observed) * torch.log1p(-safe)))
            values["probability"].append(probability)
            values["non_lapse"].append(prior)
        else:
            missing = prior.new_tensor(torch.nan)
            values["probability"].append(missing.clone())
            values["non_lapse"].append(missing.clone())

        if bool(session.feedback_valid[index]):
            category = session.category_long[index]
            emission = theta.pow(category) * (1 - theta).pow(1 - category)
            xi_post, normalizer = feedback_update(xi_pre, emission)
            values["normalizer"].append(normalizer)
        else:
            missing = prior.new_tensor(torch.nan)
            xi_post = xi_pre
            values["normalizer"].append(missing)

        if not bool(torch.all(torch.isfinite(xi_post) & (xi_post >= 0))):
            raise FloatingPointError("Pure_dynamic_block_length post-feedback joint belief is invalid")
        if not bool(torch.isclose(xi_post.sum(), xi_post.new_tensor(1.0), atol=1e-12, rtol=0)):
            raise FloatingPointError("Pure_dynamic_block_length post-feedback joint belief is not normalized")
        values["post_block"].append(block_marginal(xi_post))
        run_post = run_length_marginal(xi_post)
        values["post_run"].append(run_post)
        values["expected_run_post"].append(torch.dot(run_post, run_lengths))
        map_index_post = torch.argmax(run_post)
        values["map_run_post"].append(run_lengths[map_index_post])
        values["entropy_post"].append(-torch.xlogy(run_post, run_post).sum())
        block_switch_mass = (xi_post * state_hazard).sum(dim=1)
        switch_mass = block_switch_mass.sum()
        values["block_switch_mass"].append(block_switch_mass)
        values["switch_mass"].append(switch_mass)
        values["survival_mass"].append(xi_post.sum() - switch_mass)
        values["expected_hazard_post"].append(switch_mass)
        values["tail_post"].append(run_post[-1])
        values["post_norm_error"].append(torch.abs(xi_post.sum() - xi_post.new_tensor(1.0)))
        unreachable_post = xi_post[:, reachable:].sum()
        values["unreachable_post"].append(unreachable_post)
        if not bool(unreachable_post <= xi_post.new_tensor(1e-12)):
            raise FloatingPointError("Pure_dynamic_block_length post-feedback state has unreachable run-length mass")

        if index + 1 < session.choice_long.numel():
            xi_pre = capped_tail_hsmm_transition(
                xi_post, biased_hazard, first_long_probability=first_long_probability
            )
            values["transition_norm_error"].append(torch.abs(xi_pre.sum() - xi_pre.new_tensor(1.0)))
            xi_pre = xi_pre / xi_pre.sum()
        else:
            values["transition_norm_error"].append(xi_post.new_tensor(torch.nan))

    valid_count = int(valid_mask.sum().detach().cpu())
    if valid_nll:
        valid_nll_tensor = torch.stack(valid_nll)
        total_nll = valid_nll_tensor.sum()
        per_trial_nll = torch.full(
            session.choice_long.shape, torch.nan, dtype=valid_nll_tensor.dtype,
            device=valid_nll_tensor.device,
        ).masked_scatter(valid_mask, valid_nll_tensor)
    else:
        total_nll = parameters.as_tensor().sum() * 0
        per_trial_nll = torch.full(
            session.choice_long.shape, torch.nan, dtype=parameters.ah.dtype, device=parameters.ah.device,
        )

    prediction = PureDynamicBlockLengthPredictions(
        probability_long=torch.stack(values["probability"]),
        non_lapse_probability_long=torch.stack(values["non_lapse"]),
        prior_long=torch.stack(values["prior"]),
        emission_normalizer=torch.stack(values["normalizer"]),
        pre_choice_block_probability=torch.stack(values["pre_block"]),
        post_feedback_block_probability=torch.stack(values["post_block"]),
        pre_choice_run_length_probability=torch.stack(values["pre_run"]),
        post_feedback_run_length_probability=torch.stack(values["post_run"]),
        subjective_prototypes=theta,
        expected_run_length_pre=torch.stack(values["expected_run"]),
        expected_run_length_post=torch.stack(values["expected_run_post"]),
        map_run_length_pre=torch.stack(values["map_run"]),
        map_run_length_post=torch.stack(values["map_run_post"]),
        run_length_entropy_pre=torch.stack(values["entropy"]),
        run_length_entropy_post=torch.stack(values["entropy_post"]),
        expected_hazard_pre=torch.stack(values["expected_hazard"]),
        expected_hazard_post=torch.stack(values["expected_hazard_post"]),
        hazard_at_map_run_length_pre=torch.stack(values["hazard_at_map"]),
        total_switch_mass_post=torch.stack(values["switch_mass"]),
        total_survival_mass_post=torch.stack(values["survival_mass"]),
        block_specific_switch_mass_post=torch.stack(values["block_switch_mass"]),
        tail_probability_pre=torch.stack(values["tail"]),
        tail_probability_post=torch.stack(values["tail_post"]),
        maximum_reachable_run_length=torch.stack(values["max_reachable"]),
        pre_state_normalization_error=torch.stack(values["pre_norm_error"]),
        post_state_normalization_error=torch.stack(values["post_norm_error"]),
        transition_normalization_error=torch.stack(values["transition_norm_error"]),
        unreachable_support_mass_pre=torch.stack(values["unreachable_pre"]),
        unreachable_support_mass_post=torch.stack(values["unreachable_post"]),
        hazard_by_run_length=biased_hazard,
        neutral_hazard_by_run_length=biased_hazard / 2.0,
        valid_choice_mask=valid_mask,
        feedback_update_mask=session.feedback_valid, parameters=parameters,
    )
    tail_values = prediction.tail_probability_pre.detach()
    return PureDynamicBlockLengthSessionEvaluation(
        mouse_id=session.mouse_id, session_id=session.session_id, split_role=session.split_role,
        negative_log_likelihood=total_nll, valid_trial_count=valid_count,
        feedback_trial_count=int(session.feedback_valid.sum().detach().cpu()),
        timeline_trial_count=int(session.choice_long.numel()),
        tail_probability_sum=float(tail_values.sum().cpu()),
        mean_tail_probability_pre=float(tail_values.mean().cpu()),
        maximum_tail_probability_pre=float(tail_values.max().cpu()),
        per_trial_negative_log_likelihood=per_trial_nll, predictions=prediction,
        duration_s=session.duration_s, choice_long=session.choice_long,
    )


def evaluate_pure_dynamic_block_length_mouse_objective(
    sessions: Iterable[PureDynamicBlockLengthSessionTrials],
    raw_parameters: torch.Tensor,
    moments: TaskMoments | None = None,
    *,
    objective_weighting: PureDynamicBlockLengthObjectiveWeighting = "pooled_trials",
    required_split_role: PureDynamicBlockLengthSplitRole = "train",
    lapse_max: float = 1.0,
    parameter_epsilon: float = 1e-10,
    run_length_center: int = 23,
    maximum_run_length: int = 65,
    log_probability_epsilon: float = 1e-12,
    first_long_probability: float = 0.5,
) -> PureDynamicBlockLengthMouseObjectiveResult:
    r"""Evaluate the pooled five-parameter choice-only Pure_dynamic_block_length objective.

    Purpose
    -------
    Aggregate independent reset sessions for one mouse and one non-test split.

    Mathematical definition
    -----------------------
    .. math:: L_{pooled}=\frac{\sum_s NLL_s}{\sum_s n_s}.

    Parameter interpretation
    ------------------------
    Raw coordinates decode to ``ell_short,ell_long,ah,delta0,bh``.

    Constraints
    -----------
    Sessions share mouse and requested role; locked-test sessions are rejected.

    Causal restrictions
    -------------------
    No validation value selects checkpoints and test input cannot enter this
    objective.

    Important edge cases
    --------------------
    Zero valid choices and zero-valid equal-weight sessions are rejected.
    """

    from .parameters import decode_pure_dynamic_block_length_raw_parameters

    records = tuple(sessions)
    if not records or raw_parameters.shape != (5,):
        raise ValueError("Pure_dynamic_block_length requires sessions and raw_parameters with shape (5,)")
    if objective_weighting not in {"pooled_trials", "equal_sessions"}:
        raise ValueError("Unknown Pure_dynamic_block_length objective weighting")
    mouse_ids = {record.mouse_id for record in records}
    if len(mouse_ids) != 1 or any(record.split_role == "test" for record in records):
        raise ValueError("Pure_dynamic_block_length objective requires one mouse and excludes locked test sessions")
    if any(record.split_role != required_split_role for record in records):
        raise ValueError(f"Every Pure_dynamic_block_length session must have role {required_split_role!r}")
    parameters = decode_pure_dynamic_block_length_raw_parameters(
        raw_parameters, lapse_max=lapse_max, epsilon=parameter_epsilon
    )
    evaluations = tuple(evaluate_pure_dynamic_block_length_session(
        session, parameters, moments, run_length_center=run_length_center,
        maximum_run_length=maximum_run_length, first_long_probability=first_long_probability,
        log_probability_epsilon=log_probability_epsilon,
    ) for session in records)
    session_nll = torch.stack([item.negative_log_likelihood for item in evaluations])
    total_nll = session_nll.sum()
    total_valid = sum(item.valid_trial_count for item in evaluations)
    if total_valid == 0:
        raise ValueError("Pure_dynamic_block_length objective contains no valid choices")
    if objective_weighting == "pooled_trials":
        loss = total_nll / total_valid
    else:
        if any(item.valid_trial_count == 0 for item in evaluations):
            raise ValueError("equal_sessions is undefined for a zero-valid Pure_dynamic_block_length session")
        loss = torch.mean(session_nll / session_nll.new_tensor([item.valid_trial_count for item in evaluations]))
    if not bool(torch.isfinite(loss).detach().cpu()):
        raise FloatingPointError("Pure_dynamic_block_length mouse objective is nonfinite")
    feedback_count = sum(item.feedback_trial_count for item in evaluations)
    timeline_count = sum(item.timeline_trial_count for item in evaluations)
    tail_sum = sum(item.tail_probability_sum for item in evaluations)
    return PureDynamicBlockLengthMouseObjectiveResult(
        mouse_id=next(iter(mouse_ids)), loss=loss, total_negative_log_likelihood=total_nll,
        total_valid_trial_count=total_valid, total_feedback_trial_count=feedback_count,
        total_timeline_trial_count=timeline_count, tail_probability_sum=tail_sum,
        mean_tail_probability_pre=tail_sum / timeline_count,
        maximum_tail_probability_pre=max(item.maximum_tail_probability_pre for item in evaluations),
        objective_weighting=objective_weighting, session_evaluations=evaluations,
        parameters=parameters,
    )
