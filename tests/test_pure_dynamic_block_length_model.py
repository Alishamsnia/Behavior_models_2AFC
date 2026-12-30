"""Tests for Pure_dynamic_block_length_v1 (M2_dynamic_block_length_v1 without
its sensory readout; independent of m4_hsmm_delta_v1)."""

from __future__ import annotations

from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import tempfile
import unittest

import torch

from m0_sensory_v1.model.fit import LBFGSSettings
from m0_sensory_v1.model.m1_session import M1SessionTrials
from m0_sensory_v1.model.m2_session import evaluate_m2_session
from m2_dynamic_block_length_v1.parameters import M2DynamicBlockLengthParameters
from m2_dynamic_block_length_v1.registry import load_m2_dynamic_block_length_model_registry
from m2_dynamic_block_length_v1.session import evaluate_m2_dynamic_block_length_session
from pure_dynamic_block_length_v1.fit import (
    fit_pure_dynamic_block_length_all_initializations,
    fit_pure_dynamic_block_length_single_initialization,
)
from pure_dynamic_block_length_v1.parameters import (
    PureDynamicBlockLengthParameters,
    decode_pure_dynamic_block_length_raw_parameters,
    encode_pure_dynamic_block_length_constrained_parameters,
)
from pure_dynamic_block_length_v1.registry import load_pure_dynamic_block_length_model_registry
from pure_dynamic_block_length_v1.session import (
    evaluate_pure_dynamic_block_length_mouse_objective,
    evaluate_pure_dynamic_block_length_session,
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


def _pure(ah=-1.2, delta0=1.0, bh=0.2, ell_short=0.03, ell_long=0.05):
    return PureDynamicBlockLengthParameters(
        ell_short=torch.tensor(ell_short, dtype=DTYPE), ell_long=torch.tensor(ell_long, dtype=DTYPE),
        ah=torch.tensor(ah, dtype=DTYPE), delta0=torch.tensor(delta0, dtype=DTYPE),
        bh=torch.tensor(bh, dtype=DTYPE),
    )


def _parent(pure, w=0.07, s0=0.4, kappa=1.3):
    return M2DynamicBlockLengthParameters(
        w=torch.tensor(w, dtype=DTYPE), s0=torch.tensor(s0, dtype=DTYPE),
        ell_short=pure.ell_short, ell_long=pure.ell_long, kappa=torch.tensor(kappa, dtype=DTYPE),
        ah=pure.ah, delta0=pure.delta0, bh=pure.bh,
    )


def _lapse(prior, category, pure):
    ell = torch.where(category == 1, pure.ell_long, pure.ell_short)
    return (1 - ell) * prior + ell / 2


class PureDynamicBlockLengthModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = load_pure_dynamic_block_length_model_registry()
        cls.parent_registry = load_m2_dynamic_block_length_model_registry()

    # ----- registry and starts -------------------------------------------------

    def test_registry_preserves_parent_starts_minus_sensory(self):
        self.assertEqual(self.registry.parameter_order, ("ell_short", "ell_long", "ah", "delta0", "bh"))
        self.assertEqual(len(self.registry.initializations), 8)
        parent = {item.start_id: item for item in self.parent_registry.initializations}
        for start in self.registry.initializations:
            source = parent[start.source_m2_dynamic_block_length_start_id]
            for name in self.registry.parameter_order:
                self.assertEqual(getattr(start, name), getattr(source, name))

    def test_registry_matches_parent_contract(self):
        for name in (
            "run_length_center", "maximum_represented_run_length", "maximum_accepted_mean_tail_probability",
            "lapse_max", "parameter_epsilon", "log_probability_epsilon",
            "first_long_probability", "objective_weighting", "task_moments", "split", "optimizer",
            "scheduler", "seeds",
        ):
            self.assertEqual(getattr(self.registry, name), getattr(self.parent_registry, name), name)
        self.assertEqual(asdict(self.registry.fitting), asdict(self.parent_registry.fitting))
        # Identical convergence contract; only the free-text note differs.
        self.assertEqual(
            replace(self.registry.convergence, note=""), replace(self.parent_registry.convergence, note="")
        )
        ms, parent_ms = self.registry.multi_start_selection, self.parent_registry.multi_start_selection
        self.assertEqual(ms.winner_criterion, parent_ms.winner_criterion)
        self.assertEqual(ms.near_equal_training_nll_tolerance, parent_ms.near_equal_training_nll_tolerance)
        parent_scale = dict(zip(self.parent_registry.parameter_order, parent_ms.parameter_distance_scale))
        self.assertEqual(ms.parameter_distance_scale, tuple(parent_scale[n] for n in self.registry.parameter_order))

    def test_mouse_overlays_match_parent_overlays(self):
        for mouse in ("mc06", "mc07", "yh24lg"):
            mine = load_pure_dynamic_block_length_model_registry(
                REPOSITORY_ROOT / f"config/pure_dynamic_block_length_v1_{mouse}.json"
            )
            parent = load_m2_dynamic_block_length_model_registry(
                REPOSITORY_ROOT / f"config/m2_dynamic_block_length_v1_{mouse}.json"
            )
            self.assertEqual(mine.split, parent.split)
            self.assertEqual(mine.task_moments, parent.task_moments)

    def test_parameter_round_trip(self):
        constrained = torch.tensor([0.03, 0.2, -2.5, 1.1, 0.07], dtype=DTYPE)
        raw = encode_pure_dynamic_block_length_constrained_parameters(constrained)
        decoded = decode_pure_dynamic_block_length_raw_parameters(raw).as_tensor()
        torch.testing.assert_close(decoded, constrained, rtol=0, atol=1e-12)

    # ----- the equations -------------------------------------------------------

    def test_prior_and_belief_equal_m2_dynamic_block_length_for_any_sensory_values(self):
        session = _session(n=80, seed=4)
        pure = _pure()
        mine = evaluate_pure_dynamic_block_length_session(session, pure)
        for w, s0, kappa in ((0.02, 0.3, 0.7), (0.15, 1.0, 2.0)):
            parent = evaluate_m2_dynamic_block_length_session(
                session, _parent(pure, w=w, s0=s0, kappa=kappa), self.parent_registry.task_moments
            )
            for name in (
                "prior_long", "pre_choice_block_probability", "post_feedback_block_probability",
                "pre_choice_run_length_probability", "tail_probability_pre", "emission_normalizer",
            ):
                torch.testing.assert_close(
                    getattr(mine.predictions, name), getattr(parent.predictions, name),
                    rtol=0, atol=1e-14, equal_nan=True, msg=name,
                )

    def test_choice_probability_is_lapse_mixed_probability_matching(self):
        session = _session(n=40, seed=5)
        pure = _pure()
        result = evaluate_pure_dynamic_block_length_session(session, pure)
        prior = result.predictions.prior_long
        expected = _lapse(prior, session.category_long, pure)
        torch.testing.assert_close(result.predictions.probability_long, expected, rtol=0, atol=1e-15)
        torch.testing.assert_close(result.predictions.non_lapse_probability_long, prior, rtol=0, atol=0)
        y = session.choice_long
        nll = -(y * torch.log(expected) + (1 - y) * torch.log1p(-expected)).sum()
        torch.testing.assert_close(result.negative_log_likelihood, nll, rtol=0, atol=1e-12)

    def test_exact_bh_zero_reproduces_constant_hazard_m2_belief_beyond_cap(self):
        session = _session(n=75)  # longer than Rmax=65 to exercise the tail state
        pure = _pure(ah=-1.2, delta0=math.log(4.0), bh=0.3).with_explicit_bh(0.0)
        mine = evaluate_pure_dynamic_block_length_session(session, pure)
        parent = _parent(pure).with_explicit_bh(0.0)
        real = evaluate_m2_session(session, parent.as_m2(), self.parent_registry.task_moments)
        torch.testing.assert_close(mine.predictions.prior_long, real.predictions.prior_long, rtol=0, atol=1e-12)
        torch.testing.assert_close(
            mine.predictions.pre_choice_block_probability,
            real.predictions.pre_choice_block_probability, rtol=0, atol=1e-12,
        )

    def test_delta0_near_zero_gives_one_half_everywhere(self):
        session = _session(n=30, seed=6)
        result = evaluate_pure_dynamic_block_length_session(session, _pure(delta0=1e-10))
        torch.testing.assert_close(
            result.predictions.probability_long, torch.full_like(session.choice_long, 0.5), rtol=0, atol=1e-9,
        )

    def test_duration_is_never_read(self):
        session = _session(n=30, seed=7)
        blank = replace(session, duration_s=torch.full_like(session.duration_s, 0.5))
        pure = _pure()
        a = evaluate_pure_dynamic_block_length_session(session, pure)
        b = evaluate_pure_dynamic_block_length_session(blank, pure)
        torch.testing.assert_close(a.negative_log_likelihood, b.negative_log_likelihood, rtol=0, atol=0)

    def test_omitted_choice_adds_no_likelihood_but_belief_still_evolves(self):
        session = _session(n=20, seed=8)
        choice = session.choice_long.clone()
        choice[5] = torch.nan
        omitted = replace(session, choice_long=choice)
        result = evaluate_pure_dynamic_block_length_session(omitted, _pure())
        self.assertEqual(result.valid_trial_count, 19)
        self.assertTrue(bool(torch.isnan(result.per_trial_negative_log_likelihood[5])))
        reference = evaluate_pure_dynamic_block_length_session(session, _pure())
        torch.testing.assert_close(result.predictions.prior_long, reference.predictions.prior_long, rtol=0, atol=0)

    def test_causal_no_lookahead(self):
        session_a = _session(n=10, seed=1)
        session_b = replace(session_a, category_long=1.0 - session_a.category_long)
        a = evaluate_pure_dynamic_block_length_session(session_a, _pure())
        b = evaluate_pure_dynamic_block_length_session(session_b, _pure())
        torch.testing.assert_close(a.predictions.prior_long[0], b.predictions.prior_long[0], rtol=0, atol=1e-14)

    def test_transition_mass_conservation(self):
        result = evaluate_pure_dynamic_block_length_session(_session(n=30, seed=2), _pure())
        errors = result.predictions.transition_normalization_error[:-1]
        self.assertTrue(bool((errors.abs() < 1e-10).all()))

    def test_all_coordinate_gradients_match_finite_differences(self):
        session = _session(n=12, seed=3)
        raw = torch.tensor([-3.5, -3.0, -1.2, 0.5, -2.2], dtype=DTYPE, requires_grad=True)

        def loss_fn(vector):
            return evaluate_pure_dynamic_block_length_mouse_objective([session], vector).loss

        loss_fn(raw).backward()
        analytic = raw.grad.clone()
        epsilon = 1e-6
        for index in range(5):
            bump = torch.zeros(5, dtype=DTYPE)
            bump[index] = epsilon
            with torch.no_grad():
                numeric = (float(loss_fn(raw.detach() + bump)) - float(loss_fn(raw.detach() - bump))) / (2 * epsilon)
            self.assertAlmostEqual(float(analytic[index]), numeric, delta=1e-6)

    # ----- fitting -------------------------------------------------------------

    def test_tail_gate_rejects_convergence(self):
        strict = replace(self.registry, maximum_accepted_mean_tail_probability=-1.0)
        run = fit_pure_dynamic_block_length_single_initialization(
            [_session(n=20, seed=10)], [_session(n=20, seed=11, role="validation")],
            strict, strict.initializations[0],
            optimizer_strategy="adam", max_epochs_override=2, allow_short_convergence_budget=True,
        )
        self.assertFalse(run.tail_occupancy_acceptable)
        self.assertFalse(run.converged)
        self.assertEqual(set(dict(run.convergence_checks)), set(self.registry.convergence.required_checks))

    def test_parallel_eight_start_lbfgs_fit(self):
        train = [_session(n=40, seed=20), _session(n=40, seed=21)]
        validation = [_session(n=40, seed=22, role="validation")]
        with tempfile.TemporaryDirectory() as directory:
            result = fit_pure_dynamic_block_length_all_initializations(
                train, validation, self.registry, optimizer_strategy="lbfgs",
                lbfgs_settings=LBFGSSettings(maximum_steps=30), allow_short_convergence_budget=True,
                parallel_workers=8, cpu_threads_per_worker=1, output_directory=directory,
            )
            saved = sorted(path.name for path in Path(directory).iterdir())
            summary = json.loads((Path(directory) / "multistart_summary.json").read_text())
        self.assertEqual([run.start_id for run in result.runs], list(range(1, 9)))
        self.assertEqual(set(saved), {*(f"start_{i:02d}.json" for i in range(1, 9)), "multistart_summary.json"})
        self.assertEqual(summary["model_id"], "Pure_dynamic_block_length_v1")
        for run in result.runs:
            self.assertLessEqual(run.recalculated_best_training_mean_nll, run.initial_training_mean_nll + 1e-12)


if __name__ == "__main__":
    unittest.main()
