"""Tests for Pure_static_block_length_v1 (M2_hmm_static_v1 without its sensory
readout; the constant-hazard sibling of Pure_dynamic_block_length_v1)."""

from __future__ import annotations

from argparse import Namespace
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, replace
import importlib.util
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from m0_sensory_v1.m2_registry import load_m2_model_registry
from m0_sensory_v1.model.fit import LBFGSSettings
from m0_sensory_v1.model.m1_session import M1SessionTrials
from m0_sensory_v1.model.m2_identifiability import evaluate_m2_hazard_contrast_surface
from m0_sensory_v1.model.m2_parameters import decode_m2_raw_parameters, encode_m2_constrained_parameters
from m0_sensory_v1.model.m2_session import evaluate_m2_session
from m2_sliding_window_v1.experiment import aggregate_m2_session_initializations
from pure_dynamic_block_length_v1.parameters import PureDynamicBlockLengthParameters
from pure_dynamic_block_length_v1.registry import load_pure_dynamic_block_length_model_registry
from pure_dynamic_block_length_v1.session import evaluate_pure_dynamic_block_length_session
from pure_static_block_length_sliding_window_v1 import (
    aggregate_pure_static_block_length_session_initializations,
    clamp_fine_tune_initialization,
)
from pure_static_block_length_v1 import fit as fit_module
from pure_static_block_length_v1.analysis import build_pure_static_block_length_trial_predictions
from pure_static_block_length_v1.fit import (
    fit_pure_static_block_length_all_initializations,
    fit_pure_static_block_length_single_initialization,
)
from pure_static_block_length_v1.identifiability import (
    evaluate_pure_static_block_length_hazard_contrast_surface,
    profile_pure_static_block_length_hazard_contrast_surface,
)
from pure_static_block_length_v1.parameters import (
    PureStaticBlockLengthParameters,
    decode_pure_static_block_length_raw_parameters,
    encode_pure_static_block_length_constrained_parameters,
)
from pure_static_block_length_v1.registry import load_pure_static_block_length_model_registry
from pure_static_block_length_v1.session import (
    evaluate_pure_static_block_length_mouse_objective,
    evaluate_pure_static_block_length_session,
)

DTYPE = torch.float64
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _session(n=75, seed=0, role="train"):
    g = torch.Generator().manual_seed(seed)
    duration = torch.where(
        torch.rand(n, generator=g) < 0.5,
        0.2 + 0.6 * torch.rand(n, generator=g),
        1.7 + 0.6 * torch.rand(n, generator=g),
    ).to(DTYPE)
    category = (torch.rand(n, generator=g) < 0.5).to(DTYPE)
    choice = (torch.rand(n, generator=g) < 0.5).to(DTYPE)
    feedback = torch.rand(n, generator=g) < 0.9
    return M1SessionTrials(
        mouse_id="mouse", session_id=f"sess{seed}", duration_s=duration,
        choice_long=choice, category_long=category, feedback_valid=feedback, split_role=role,
    )


PURE_VALUES = (0.03, 0.08, -2.3, 1.1)


def _pure(values=PURE_VALUES):
    return decode_pure_static_block_length_raw_parameters(
        encode_pure_static_block_length_constrained_parameters(torch.tensor(values, dtype=DTYPE))
    )


def _m2(values=PURE_VALUES, w=0.07, s0=0.4, kappa=1.3):
    ell_short, ell_long, ah, delta0 = values
    constrained = torch.tensor([w, s0, ell_short, ell_long, kappa, ah, delta0], dtype=DTYPE)
    return decode_m2_raw_parameters(encode_m2_constrained_parameters(constrained))


def _lapse(prior, category, pure):
    ell = torch.where(category == 1, pure.ell_long, pure.ell_short)
    return (1 - ell) * prior + ell / 2


def _load_runner():
    spec = importlib.util.spec_from_file_location(
        "pure_static_test_runner", REPOSITORY_ROOT / "scripts/run_pure_static_block_length_sliding_window.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _options(strategy="lbfgs"):
    return Namespace(
        optimizer=strategy, max_epochs=None, learning_rate=None, adam_warmup_epochs=1000,
        lbfgs_max_steps=250, lbfgs_learning_rate=1., lbfgs_history_size=10,
        lbfgs_max_evaluations=20, lbfgs_tolerance_grad=1e-9, lbfgs_tolerance_change=1e-12,
        workflow="full_session_matched", identifiability_grid_points=0, resume=True,
        rolling_workers=8, rolling_threads_per_worker=1,
    )


class PureStaticBlockLengthModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = load_pure_static_block_length_model_registry()
        cls.parent_registry = load_m2_model_registry()
        cls.runner = _load_runner()

    # ----- registry and starts -------------------------------------------------

    def test_registry_preserves_parent_starts_minus_sensory(self):
        self.assertEqual(self.registry.parameter_order, ("ell_short", "ell_long", "ah", "delta0"))
        self.assertEqual(len(self.registry.initializations), 8)
        parent = {item.start_id: item for item in self.parent_registry.initializations}
        for start in self.registry.initializations:
            self.assertEqual(start.source_m2_start_id, start.start_id)
            source = parent[start.source_m2_start_id]
            for name in self.registry.parameter_order:
                self.assertEqual(getattr(start, name), getattr(source, name))

    def test_registry_matches_parent_contract(self):
        for name in (
            "lapse_max", "parameter_epsilon", "log_probability_epsilon", "first_long_probability",
            "neutral_hazard_scale", "state_order", "objective_weighting", "task_moments", "split",
            "optimizer", "scheduler", "seeds",
        ):
            self.assertEqual(getattr(self.registry, name), getattr(self.parent_registry, name), name)
        self.assertEqual(
            replace(self.registry.convergence, note=""), replace(self.parent_registry.convergence, note="")
        )
        self.assertEqual(len(self.registry.convergence.required_checks), 7)
        ms, parent_ms = self.registry.multi_start_selection, self.parent_registry.multi_start_selection
        for name in (
            "winner_criterion", "near_equal_training_nll_tolerance",
            "identifiability_parameter_distance_threshold", "additional_starts_policy",
        ):
            self.assertEqual(getattr(ms, name), getattr(parent_ms, name), name)
        parent_scale = dict(zip(self.parent_registry.parameter_order, parent_ms.parameter_distance_scale))
        self.assertEqual(ms.parameter_distance_scale, tuple(parent_scale[n] for n in self.registry.parameter_order))
        sibling = load_pure_dynamic_block_length_model_registry()
        self.assertEqual(asdict(self.registry.fitting), asdict(sibling.fitting))
        self.assertEqual(asdict(LBFGSSettings()), {
            "maximum_steps": self.registry.fitting.lbfgs_maximum_steps,
            "learning_rate": self.registry.fitting.lbfgs_learning_rate,
            "history_size": self.registry.fitting.lbfgs_history_size,
            "maximum_evaluations_per_step": self.registry.fitting.lbfgs_maximum_evaluations_per_step,
            "tolerance_grad": self.registry.fitting.lbfgs_tolerance_grad,
            "tolerance_change": self.registry.fitting.lbfgs_tolerance_change,
            "line_search_fn": self.registry.fitting.lbfgs_line_search_fn,
        })

    def test_mouse_overlays_match_parent_overlays(self):
        for mouse in ("mc06", "mc07", "yh24lg"):
            mine = load_pure_static_block_length_model_registry(
                REPOSITORY_ROOT / f"config/pure_static_block_length_v1_{mouse}.json"
            )
            parent = load_m2_model_registry(REPOSITORY_ROOT / f"config/m2_hmm_static_v1_{mouse}.json")
            self.assertEqual(mine.split, parent.split)
            self.assertEqual(mine.task_moments, parent.task_moments)
            self.assertEqual(mine.initializations, self.registry.initializations)

    def test_registry_rejects_contract_drift(self):
        config = json.loads((REPOSITORY_ROOT / "config/pure_static_block_length_v1.json").read_text())
        for mutate in (
            lambda c: c["convergence"].__setitem__("gradient_norm_tolerance", 1e-6),
            lambda c: c["convergence"]["required_checks"].append("tail_occupancy_acceptable"),
            lambda c: c["multi_start_selection"].__setitem__("parameter_distance_scale", [0.2, 1.0, 2.0, 1.0]),
            lambda c: c["hmm"].__setitem__("neutral_hazard_scale", 1.0),
            lambda c: c["readout"].__setitem__("duration_read", True),
        ):
            changed = deepcopy(config)
            mutate(changed)
            # Written beside the real registries so relative artifact paths resolve.
            path = REPOSITORY_ROOT / "config" / ".pure_static_block_length_drift_test.json"
            try:
                path.write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    load_pure_static_block_length_model_registry(path)
            finally:
                path.unlink(missing_ok=True)

    def test_parameter_round_trip_and_m2_transforms(self):
        constrained = torch.tensor(PURE_VALUES, dtype=DTYPE)
        raw = encode_pure_static_block_length_constrained_parameters(constrained)
        torch.testing.assert_close(decode_pure_static_block_length_raw_parameters(raw).as_tensor(), constrained, rtol=0, atol=1e-12)
        m2_raw = encode_m2_constrained_parameters(torch.tensor([0.07, 0.4, *PURE_VALUES[:2], 1.3, *PURE_VALUES[2:]], dtype=DTYPE))
        torch.testing.assert_close(raw, m2_raw[[2, 3, 5, 6]], rtol=0, atol=0)
        pure, m2 = _pure(), _m2()
        for name in ("ell_short", "ell_long", "ah", "delta0", "hazard"):
            self.assertTrue(torch.equal(getattr(pure, name), getattr(m2, name)), name)
        self.assertTrue(torch.equal(pure.prototypes(), m2.prototypes()))

    # ----- the equations -------------------------------------------------------

    def test_prior_and_belief_equal_m2_hmm_static_for_any_sensory_values(self):
        session = _session(n=120, seed=4)
        mine = evaluate_pure_static_block_length_session(session, _pure())
        for w, s0, kappa in ((0.02, 0.3, 0.7), (0.15, 1.0, 2.0)):
            parent = evaluate_m2_session(session, _m2(w=w, s0=s0, kappa=kappa), self.parent_registry.task_moments)
            for name in (
                "prior_long", "pre_choice_block_probability", "post_feedback_block_probability",
                "emission_normalizer", "subjective_prototypes", "feedback_update_mask",
            ):
                torch.testing.assert_close(
                    getattr(mine.predictions, name), getattr(parent.predictions, name),
                    rtol=0, atol=0, equal_nan=True, msg=name,
                )

    def test_choice_probability_is_lapse_mixed_probability_matching(self):
        session = _session(n=40, seed=5)
        pure = _pure()
        result = evaluate_pure_static_block_length_session(session, pure)
        prior = result.predictions.prior_long
        expected = _lapse(prior, session.category_long, pure)
        torch.testing.assert_close(result.predictions.probability_long, expected, rtol=0, atol=1e-15)
        torch.testing.assert_close(result.predictions.non_lapse_probability_long, prior, rtol=0, atol=0)
        y = session.choice_long
        nll = -(y * torch.log(expected) + (1 - y) * torch.log1p(-expected)).sum()
        torch.testing.assert_close(result.negative_log_likelihood, nll, rtol=0, atol=1e-12)

    def test_equals_pure_dynamic_block_length_at_bh_zero(self):
        session = _session(n=90, seed=9)  # longer than Rmax=65 to exercise the HSMM tail state
        pure = _pure((0.04, 0.06, -1.7, math.log(4.0)))
        dynamic = PureDynamicBlockLengthParameters(
            ell_short=pure.ell_short, ell_long=pure.ell_long, ah=pure.ah, delta0=pure.delta0,
            bh=torch.tensor(0.0, dtype=DTYPE),
        )
        mine = evaluate_pure_static_block_length_session(session, pure)
        sibling = evaluate_pure_dynamic_block_length_session(session, dynamic)
        for name in ("prior_long", "probability_long", "pre_choice_block_probability", "post_feedback_block_probability"):
            torch.testing.assert_close(
                getattr(mine.predictions, name), getattr(sibling.predictions, name),
                rtol=0, atol=1e-12, equal_nan=True, msg=name,
            )
        torch.testing.assert_close(mine.negative_log_likelihood, sibling.negative_log_likelihood, rtol=0, atol=1e-10)

    def test_transition_is_m1_m2_constant_hazard_matrix(self):
        pure = _pure()
        hazard = float(pure.hazard)
        q = self.registry.first_long_probability
        session = M1SessionTrials(
            mouse_id="m", session_id="s", duration_s=torch.ones(2, dtype=DTYPE),
            choice_long=torch.tensor([1.0, 0.0], dtype=DTYPE), category_long=torch.tensor([1.0, 0.0], dtype=DTYPE),
            feedback_valid=torch.tensor([False, False]), split_role="train",
        )
        result = evaluate_pure_static_block_length_session(session, pure, first_long_probability=q)
        expected = torch.tensor([1 - hazard / 2, hazard / 2 * (1 - q), hazard / 2 * q], dtype=DTYPE)
        torch.testing.assert_close(result.predictions.pre_choice_block_probability[1], expected, rtol=0, atol=1e-15)

    def test_delta0_near_zero_gives_one_half_everywhere(self):
        session = _session(n=30, seed=6)
        result = evaluate_pure_static_block_length_session(session, _pure((0.03, 0.08, -2.3, 2e-10)))
        torch.testing.assert_close(
            result.predictions.probability_long, torch.full_like(session.choice_long, 0.5), rtol=0, atol=1e-9,
        )

    def test_duration_is_never_read(self):
        session = _session(n=30, seed=7)
        blank = replace(session, duration_s=torch.full_like(session.duration_s, torch.nan))
        a = evaluate_pure_static_block_length_session(session, _pure())
        b = evaluate_pure_static_block_length_session(blank, _pure())
        torch.testing.assert_close(a.negative_log_likelihood, b.negative_log_likelihood, rtol=0, atol=0)
        self.assertEqual(a.valid_trial_count, b.valid_trial_count)

    def test_omitted_choice_adds_no_likelihood_but_belief_still_evolves(self):
        session = _session(n=20, seed=8)
        choice = session.choice_long.clone()
        choice[5] = torch.nan
        omitted = replace(session, choice_long=choice)
        result = evaluate_pure_static_block_length_session(omitted, _pure())
        self.assertEqual(result.valid_trial_count, 19)
        self.assertTrue(bool(torch.isnan(result.per_trial_negative_log_likelihood[5])))
        reference = evaluate_pure_static_block_length_session(session, _pure())
        torch.testing.assert_close(result.predictions.prior_long, reference.predictions.prior_long, rtol=0, atol=0)

    def test_causal_no_lookahead_and_session_reset(self):
        session_a = _session(n=10, seed=1)
        session_b = replace(session_a, category_long=1.0 - session_a.category_long)
        a = evaluate_pure_static_block_length_session(session_a, _pure())
        b = evaluate_pure_static_block_length_session(session_b, _pure())
        torch.testing.assert_close(a.predictions.prior_long[0], b.predictions.prior_long[0], rtol=0, atol=0)
        torch.testing.assert_close(a.predictions.pre_choice_block_probability[0], torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE))
        self.assertEqual(float(a.predictions.prior_long[0]), 0.5)

    def test_objective_is_pooled_mean_and_rejects_test_role(self):
        sessions = [_session(n=30, seed=11), _session(n=50, seed=12)]
        raw = encode_pure_static_block_length_constrained_parameters(torch.tensor(PURE_VALUES, dtype=DTYPE))
        objective = evaluate_pure_static_block_length_mouse_objective(sessions, raw)
        separate = [evaluate_pure_static_block_length_session(item, _pure()) for item in sessions]
        expected = sum(item.negative_log_likelihood for item in separate) / sum(item.valid_trial_count for item in separate)
        torch.testing.assert_close(objective.loss, expected, rtol=0, atol=1e-15)
        with self.assertRaises(ValueError):
            evaluate_pure_static_block_length_mouse_objective([_session(role="test")], raw, required_split_role="test")
        with self.assertRaises(ValueError):
            evaluate_pure_static_block_length_mouse_objective(sessions, torch.zeros(5, dtype=DTYPE))

    def test_all_coordinate_gradients_match_finite_differences(self):
        session = _session(n=12, seed=3)
        raw = torch.tensor([-3.5, -3.0, -1.2, 0.5], dtype=DTYPE, requires_grad=True)

        def loss_fn(vector):
            return evaluate_pure_static_block_length_mouse_objective([session], vector).loss

        loss_fn(raw).backward()
        analytic = raw.grad.clone()
        epsilon = 1e-6
        for index in range(4):
            bump = torch.zeros(4, dtype=DTYPE)
            bump[index] = epsilon
            with torch.no_grad():
                numeric = (float(loss_fn(raw.detach() + bump)) - float(loss_fn(raw.detach() - bump))) / (2 * epsilon)
            self.assertAlmostEqual(float(analytic[index]), numeric, delta=1e-6)

    # ----- fitting -------------------------------------------------------------

    def test_convergence_checks_use_parent_names_and_exception_semantics(self):
        train, validation = [_session(n=30, seed=10)], [_session(n=30, seed=11, role="validation")]
        clean = fit_pure_static_block_length_single_initialization(
            train, validation, self.registry, self.registry.initializations[0],
            optimizer_strategy="lbfgs", lbfgs_settings=LBFGSSettings(maximum_steps=5),
            allow_short_convergence_budget=True,
        )
        self.assertEqual(tuple(name for name, _ in clean.convergence_checks), self.registry.convergence.required_checks)
        real = fit_module._objective
        calls = {"n": 0}

        def failing(sessions, raw, registry, role):
            calls["n"] += 1
            if calls["n"] == 6:
                raise FloatingPointError("Pure_static_block_length injected normalization failure")
            return real(sessions, raw, registry, role)

        with patch.object(fit_module, "_objective", side_effect=failing):
            failed = fit_pure_static_block_length_single_initialization(
                train, validation, self.registry, self.registry.initializations[0],
                optimizer_strategy="lbfgs", lbfgs_settings=LBFGSSettings(maximum_steps=30),
                allow_short_convergence_budget=True,
            )
        checks = dict(failed.convergence_checks)
        self.assertFalse(checks["no_parameter_transform_errors"])
        self.assertFalse(checks["no_probability_normalization_errors"])
        self.assertFalse(failed.converged)
        self.assertEqual(failed.nonfinite_event_count, 1)
        self.assertEqual(failed.termination_reason, "lbfgs_line_search_or_transform_failure")

    def test_parallel_eight_start_lbfgs_fit_and_winner_rule(self):
        train = [_session(n=60, seed=20), _session(n=60, seed=21)]
        validation = [_session(n=60, seed=22, role="validation")]
        with tempfile.TemporaryDirectory() as directory:
            result = fit_pure_static_block_length_all_initializations(
                train, validation, self.registry, optimizer_strategy="lbfgs",
                lbfgs_settings=LBFGSSettings(maximum_steps=60), allow_short_convergence_budget=True,
                parallel_workers=8, cpu_threads_per_worker=1, output_directory=directory,
            )
            saved = {path.name for path in Path(directory).iterdir()}
            summary = json.loads((Path(directory) / "multistart_summary.json").read_text())
        self.assertEqual([run.start_id for run in result.runs], list(range(1, 9)))
        self.assertEqual(saved, {*(f"start_{i:02d}.json" for i in range(1, 9)), "multistart_summary.json"})
        self.assertEqual(summary["model_id"], "Pure_static_block_length_v1")
        for run in result.runs:
            self.assertLessEqual(run.recalculated_best_training_mean_nll, run.initial_training_mean_nll + 1e-12)
        converged = [run for run in result.runs if run.converged]
        if converged:
            best = min(converged, key=lambda run: run.recalculated_best_training_mean_nll)
            self.assertEqual(result.winner_start_id, best.start_id)
        else:
            self.assertIsNone(result.winner_start_id)

    # ----- sliding-window consistency with M2_hmm_static -----------------------

    def test_legacy_aggregation_equals_m2_rules_for_shared_coordinates(self):
        windows = (
            SimpleNamespace(window_id=1, training_session_ids=("a", "b")),
            SimpleNamespace(window_id=2, training_session_ids=("b", "c")),
        )
        assignments = pd.DataFrame({
            "mouse_id": ["m"] * 4, "session_id": ["a", "b", "c", "d"], "chronological_rank": [1, 2, 3, 4],
        })
        pure = {1: [0.03, 0.10, -2.0, 1.1], 2: [0.05, 0.20, -3.0, 1.6]}
        m2 = {key: [0.07, 0.4, v[0], v[1], 1.3, v[2], v[3]] for key, v in pure.items()}
        mine = aggregate_pure_static_block_length_session_initializations(assignments, windows, pure)
        parent = aggregate_m2_session_initializations(assignments, windows, m2)
        for column in (
            "initial_ell_short", "initial_ell_long", "initial_ah", "initial_delta0", "initial_hazard",
            "initial_theta_S", "initial_theta_L", "window_sd_hazard", "contributing_window_ids", "initialization_policy",
        ):
            pd.testing.assert_series_equal(mine[column], parent[column], check_exact=True, obj=column)

    def test_fine_tune_clamp_is_the_parent_function(self):
        self.assertIs(self.runner.clamp_fine_tune_initialization, clamp_fine_tune_initialization)
        names = self.registry.parameter_order
        values, adjusted = clamp_fine_tune_initialization(
            [1e-8, 0.3, -2.0, 1.1], names,
            parameter_epsilon=self.registry.parameter_epsilon, lapse_max=self.registry.lapse_max,
        )
        self.assertEqual(values, [1e-8, 0.3, -2.0, 1.1])
        self.assertEqual(adjusted, ())
        values, adjusted = clamp_fine_tune_initialization(
            [0.0, 1.0, -2.0, 1e-10], names,
            parameter_epsilon=self.registry.parameter_epsilon, lapse_max=self.registry.lapse_max,
        )
        self.assertEqual(values, [1e-6, 1.0 - 1e-6, -2.0, 1e-10 + 1e-6])
        self.assertEqual(adjusted, ("ell_short", "ell_long", "delta0"))

    def test_identifiability_grid_matches_m2_axes_and_preserves_other_raw_values(self):
        session = _session(n=40, seed=30)
        pure_raw = torch.tensor([50.0, -1000.0, -2.0, 1.0], dtype=DTYPE)  # saturated lapses
        seen = []
        from pure_static_block_length_v1 import identifiability
        real = identifiability._objective

        def observe(records, candidate, registry, role):
            seen.append(candidate.clone())
            return real(records, candidate, registry, role)

        with patch.object(identifiability, "_objective", side_effect=observe):
            mine = evaluate_pure_static_block_length_hazard_contrast_surface([session], pure_raw, self.registry, grid_points=5)
        for candidate in seen:
            torch.testing.assert_close(candidate[:2], pure_raw[:2], rtol=0, atol=0)
        self.assertTrue(np.isfinite(mine.mean_nll).all())
        m2_raw = encode_m2_constrained_parameters(torch.tensor(
            [0.07, 0.4, 0.3, 0.2, 1.3, *decode_pure_static_block_length_raw_parameters(pure_raw).as_tensor()[2:].tolist()],
            dtype=DTYPE,
        ))
        parent = evaluate_m2_hazard_contrast_surface([session], m2_raw, self.parent_registry, grid_points=5)
        for column in ("ah", "hazard", "delta0", "theta_short", "theta_long"):
            np.testing.assert_allclose(mine[column], parent[column], rtol=0, atol=1e-12, err_msg=column)
        profiled = profile_pure_static_block_length_hazard_contrast_surface(
            [session], pure_raw, self.registry, grid_points=3, maximum_lbfgs_steps=2,
        )
        self.assertEqual(len(profiled), 9)
        self.assertTrue(np.isfinite(profiled.mean_nll).all())
        np.testing.assert_allclose(profiled.profiled_ah, profiled.ah, atol=1e-12)
        np.testing.assert_allclose(profiled.profiled_delta0, profiled.delta0, atol=1e-9)

    def test_trial_predictions_use_m2_column_names(self):
        session = _session(n=25, seed=31)
        frame = pd.DataFrame({
            "mouse_id": "mouse", "session_id": "s", "trial_index": np.arange(25),
            "duration_s": session.duration_s.numpy(), "choice_long": session.choice_long.numpy(),
            "category_long": session.category_long.numpy(), "feedback_valid": session.feedback_valid.numpy(),
            "true_block": ["N"] * 10 + ["S"] * 15, "split_role": "train",
        })
        raw = encode_pure_static_block_length_constrained_parameters(torch.tensor(PURE_VALUES, dtype=DTYPE))
        table = build_pure_static_block_length_trial_predictions(frame, raw.tolist(), self.registry)
        for column in (
            "model_probability_long", "model_non_lapse_probability_long", "model_prior_long",
            "model_emission_normalizer", "model_pre_choice_probability_N", "model_post_feedback_probability_L",
            "model_subjective_prototype_S", "per_trial_negative_log_likelihood", "model_evaluated",
            "model_feedback_updated", "model_probability_true_block", "fitted_hazard", "fitted_biased_hazard",
            "derived_neutral_hazard", "fitted_subjective_mean_block_duration_trials",
            "fitted_biased_mean_block_duration_trials", "derived_neutral_mean_block_duration_trials",
            "fitted_delta0_distance_from_log4",
        ):
            self.assertIn(column, table.columns)
        np.testing.assert_allclose(
            table.model_probability_long,
            evaluate_pure_static_block_length_session(session, _pure()).predictions.probability_long.numpy(),
            rtol=0, atol=0,
        )

    # ----- runner resume -------------------------------------------------------

    def test_resume_compares_every_active_optimizer_control(self):
        train, validation = [_session(n=30, seed=40)], [_session(n=30, seed=41, role="validation")]
        record = fit_pure_static_block_length_single_initialization(
            train, validation, self.registry, self.registry.initializations[0],
            optimizer_strategy="lbfgs", lbfgs_settings=LBFGSSettings(maximum_steps=25),
        ).as_dict()
        requested = _options()
        requested.lbfgs_max_steps = 25
        self.assertFalse(self.runner._optimizer_settings_are_stale(record, requested, self.registry))
        for name, value in (("lbfgs_max_steps", 26), ("lbfgs_history_size", 5), ("lbfgs_tolerance_grad", 1e-7), ("optimizer", "hybrid")):
            changed = deepcopy(requested)
            setattr(changed, name, value)
            self.assertTrue(self.runner._optimizer_settings_are_stale(record, changed, self.registry), name)
        ignored = deepcopy(requested)
        ignored.rolling_workers = 1
        ignored.adam_warmup_epochs = 7
        self.assertFalse(self.runner._optimizer_settings_are_stale(record, ignored, self.registry))
        self.assertTrue(self.runner._optimizer_settings_are_stale({}, requested, self.registry))
        # The runner compares the JSON-reloaded record with the clamped start values.
        saved = json.loads(json.dumps(record))
        self.assertEqual(
            saved["initial_constrained_parameters"],
            [float(v) for v in self.registry.initializations[0].constrained_tensor()],
        )

    def test_changed_rolling_budget_refits_even_when_outputs_exist(self):
        args = _options()
        args.lbfgs_max_steps = 1000
        window = SimpleNamespace(window_id=1, directory_name="window_001", training_session_ids=("s",),
                                 validation_session_ids=("v",), training_ranks=(1,), validation_ranks=(2,), test_rank=3)
        saved_run = {
            "optimizer_strategy": "lbfgs",
            "optimizer_settings": {
                "strategy": "lbfgs", "backend": "torch", "full_batch": True,
                "adam": {"maximum_epochs": 0, "initial_learning_rate": 0.01, "scheduler": "registered_reduce_on_plateau"},
                "lbfgs": LBFGSSettings().as_dict(),
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / window.directory_name
            output.mkdir()
            (output / "fit_result.json").write_text(json.dumps({"runs": [saved_run]}))
            (output / "window_manifest.json").write_text(json.dumps({"status": "complete"}))
            with ExitStack() as stack:
                for name, value in (("figure_outputs_are_current", True), ("_optional_outputs_current", True),
                                    ("result_registry_is_stale", False), ("manifest_fingerprint_is_stale", False)):
                    stack.enter_context(patch.object(self.runner, name, return_value=value))
                stack.enter_context(patch.object(self.runner, "_sessions", return_value=()))
                fitting = stack.enter_context(patch.object(
                    self.runner, "fit_pure_static_block_length_all_initializations",
                    side_effect=RuntimeError("refit reached"),
                ))
                with self.assertRaisesRegex(RuntimeError, "refit reached"):
                    self.runner._fit_window(None, window, self.registry, args, Path(directory))
                self.assertEqual(fitting.call_args.kwargs["lbfgs_settings"].maximum_steps, 1000)


if __name__ == "__main__":
    unittest.main()
