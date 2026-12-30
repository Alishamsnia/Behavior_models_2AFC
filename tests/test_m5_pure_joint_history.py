"""Independent scientific and optimization checks for pure joint-prior M5."""

from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from extended_action_v1.parameters import decode_extended_action_raw_parameters
from extended_action_v1.session import evaluate_extended_action_session
from extended_wsls_v1.parameters import decode_extended_wsls_raw_parameters
from extended_wsls_v1.session import evaluate_extended_wsls_session
from pure_dynamic_block_length_v1.parameters import decode_pure_dynamic_block_length_raw_parameters
from pure_dynamic_block_length_v1.session import evaluate_pure_dynamic_block_length_session
from m0_sensory_v1.model.m1_session import M1SessionTrials
from m5_pure_joint_history_v1.analysis import allocation_diagnostics
from m5_pure_joint_history_v1.fit import FitSettings, fit, optimize_block, optimize_weights, stationarity
from m5_pure_joint_history_v1.model import ModelSettings, Objective, delta_history, histories
from m5_pure_joint_history_v1.parameters import Checkpoint, decode, encode, validate_weights
from m5_pure_joint_history_v1.registry import load_registry

DT = torch.float64
torch.set_num_threads(1)


def raw_parameters():
    return encode(torch.tensor([.08, .12, -.7, -1.1, -3., 1.2, .07], dtype=DT))


def session(length=12, session_id="session", role="train"):
    category = torch.tensor(([0., 1., 1., 0., 0., 1.]*(length//6+1))[:length], dtype=DT)
    choices = category.clone()
    choices[2::5] = 1-choices[2::5]
    choices[4::9] = torch.nan
    duration = torch.where(category == 1, 1.9, .6).to(DT)
    duration[3] = torch.nan
    feedback = torch.ones(length, dtype=torch.bool)
    feedback[1::7] = False
    category[1] = torch.nan  # A valid action still updates, but is not scored.
    return M1SessionTrials("mouse", session_id, duration, choices, category, feedback, role)


def source_evaluation(name, s, own_raw, settings=None):
    """Actual source evaluators, never joint-model generated reference data."""
    settings = settings or ModelSettings()
    decoders = {"action": decode_extended_action_raw_parameters,
                "wsls": decode_extended_wsls_raw_parameters,
                "dynamic": decode_pure_dynamic_block_length_raw_parameters}
    p = decoders[name](own_raw, lapse_max=settings.lapse_max, epsilon=settings.parameter_epsilon)
    if name == "action":
        return evaluate_extended_action_session(s, p, None, initial_pi=settings.initial_pi,
            log_probability_epsilon=settings.log_probability_epsilon)
    if name == "wsls":
        return evaluate_extended_wsls_session(s, p, None, initial_pi=settings.initial_pi,
            log_probability_epsilon=settings.log_probability_epsilon)
    return evaluate_pure_dynamic_block_length_session(s, p,
        run_length_center=settings.run_length_center, maximum_run_length=settings.maximum_run_length,
        first_long_probability=settings.first_long_probability,
        log_probability_epsilon=settings.log_probability_epsilon)


class ScientificTests(unittest.TestCase):
    def test_coordinates_and_simplex(self):
        raw = raw_parameters()
        torch.testing.assert_close(encode(decode(raw).as_tensor()), raw, rtol=1e-13, atol=1e-13)
        self.assertEqual(len(raw), 7)
        for weights in [(1., 0.), (0., 1.), (0., 0.), (.2, .3)]:
            validate_weights(torch.tensor(weights, dtype=DT))
        for weights in [(-.1, .2), (.8, .3), (float("nan"), 0)]:
            with self.assertRaises(ValueError):
                validate_weights(torch.tensor(weights, dtype=DT))
        for raw in [torch.zeros(10, dtype=DT), torch.zeros(7, dtype=torch.float32)]:
            with self.assertRaises(ValueError):
                decode(raw)
        with self.assertRaises(ValueError):
            Checkpoint(tuple(raw_parameters().tolist()), (.3, .3), "sensory_only")

    def test_exact_three_source_boundaries_beyond_cap_and_saturated_alphas(self):
        s = session(80)
        for logits in [(-.7, -1.1), (100., -100.), (-100., 100.)]:
            raw = raw_parameters()
            raw[2:4] = torch.tensor(logits, dtype=DT)
            objective = Objective([s])
            for name, indices, weights in [("action", [0, 1, 2], (1., 0.)),
                                          ("wsls", [0, 1, 3], (0., 1.)),
                                          ("dynamic", [0, 1, 4, 5, 6], (0., 0.))]:
                with self.subTest(name=name, logits=logits):
                    reference = source_evaluation(name, s, raw[indices])
                    _, results = objective.evaluate(raw, torch.tensor(weights, dtype=DT))
                    result = results[0]
                    torch.testing.assert_close(result["probability_long"], reference.predictions.probability_long,
                                               rtol=1e-12, atol=1e-12, equal_nan=True)
                    torch.testing.assert_close(result["negative_log_likelihood"], reference.negative_log_likelihood,
                                               rtol=1e-12, atol=1e-12)
                    torch.testing.assert_close(result["valid_mask"], reference.predictions.valid_choice_mask)
                    if name == "dynamic":
                        torch.testing.assert_close(result["histories"].dynamic, reference.predictions.prior_long)
                        torch.testing.assert_close(result["histories"].tail, reference.predictions.tail_probability_pre)

    def test_joint_prior_shared_lapse_and_duration_independence(self):
        raw = raw_parameters()
        p = decode(raw)
        s = session()
        objective = Objective([s])
        w = torch.tensor([.2, .3], dtype=DT)
        loss, (result,) = objective.evaluate(raw, w)
        state, mask = result["histories"], result["valid_mask"]
        prior = .2*state.action+.3*state.wsls+.5*state.dynamic
        epsilon = torch.where(s.category_long[mask] == 1, p.ell_long, p.ell_short)
        torch.testing.assert_close(result["prior_long"], prior, rtol=0, atol=0)
        torch.testing.assert_close(result["probability_long"][mask], (1-epsilon)*prior[mask]+epsilon/2)
        self.assertTrue(bool(mask[3]))  # NaN duration still scored.
        self.assertFalse(bool(mask[1]))  # Missing category excluded.
        altered = replace(s, duration_s=torch.full_like(s.duration_s, float("nan")))
        loss2, (result2,) = Objective([altered]).evaluate(raw, w)
        torch.testing.assert_close(loss, loss2, rtol=0, atol=0)
        torch.testing.assert_close(result["probability_long"], result2["probability_long"], equal_nan=True)

    def test_history_gates_independent_reference_and_causality(self):
        s = session()
        for driver, alpha in [("action", .25), ("wsls", .4)]:
            actual = delta_history(s, torch.tensor(alpha, dtype=DT), driver=driver)
            values = s.choice_long.tolist() if driver == "action" else s.category_long.tolist()
            gates = [x in (0., 1.) for x in values] if driver == "action" else s.feedback_valid.tolist()
            expected, current = [], .5
            for value, gate in zip(values, gates, strict=True):
                expected.append(current)
                if gate:
                    current += alpha*(value-current)
            torch.testing.assert_close(actual, torch.tensor(expected, dtype=DT), rtol=0, atol=1e-15)
        raw, w = raw_parameters(), torch.tensor([.2, .3], dtype=DT)
        _, (before,) = Objective([s]).evaluate(raw, w)
        for field in ["choice_long", "category_long"]:
            changed = getattr(s, field).clone()
            changed[2] = 1-changed[2]
            _, (after,) = Objective([replace(s, **{field: changed})]).evaluate(raw, w)
            for name in ["action", "wsls", "dynamic"]:
                torch.testing.assert_close(getattr(before["histories"], name)[:3],
                                           getattr(after["histories"], name)[:3], rtol=0, atol=0)
        # Omission at trial 4 delivers category feedback but no action update.
        state = before["histories"]
        self.assertEqual(float(state.action[4]), float(state.action[5]))
        self.assertNotEqual(float(state.wsls[4]), float(state.wsls[5]))
        self.assertNotEqual(float(state.action[1]), float(state.action[2]))

    def test_all_nine_gradients_finite_differences(self):
        objective = Objective([session()])
        raw = raw_parameters().requires_grad_(True)
        weights = torch.tensor([.35, .25], dtype=DT, requires_grad=True)
        loss, _ = objective.evaluate(raw, weights)
        gradients = torch.autograd.grad(loss, (raw, weights))
        vector = torch.cat((raw.detach(), weights.detach()))
        differences = []
        for index in range(9):
            step = torch.zeros_like(vector)
            step[index] = 1e-5
            plus, _ = objective.evaluate((vector+step)[:7], (vector+step)[7:])
            minus, _ = objective.evaluate((vector-step)[:7], (vector-step)[7:])
            differences.append(float((plus-minus)/2e-5))
        torch.testing.assert_close(torch.cat(gradients), torch.tensor(differences, dtype=DT),
                                   rtol=2e-4, atol=1e-7)

    def test_cache_replay_and_gradients_for_each_block(self):
        objective = Objective([session()])
        raw, weights = raw_parameters(), torch.tensor([.35, .25], dtype=DT)
        cache = objective.cache(raw)
        for block, indices in [("lapse", [0, 1]), ("action", [2]), ("wsls", [3]), ("dynamic", [4, 5, 6])]:
            candidate = raw.clone()
            candidate[indices] += .03
            candidate.requires_grad_(True)
            full, _ = objective.evaluate(candidate, weights)
            cached, _ = objective.evaluate(candidate, weights, cache=cache,
                                           active=None if block == "lapse" else block)
            torch.testing.assert_close(full, cached, rtol=1e-13, atol=1e-13)
            g1, = torch.autograd.grad(full, candidate)
            g2, = torch.autograd.grad(cached, candidate)
            torch.testing.assert_close(g1[indices], g2[indices], rtol=1e-12, atol=1e-12)

    def test_session_resets_pooling_and_training_role_guards(self):
        one, two = session(session_id="one"), session(18, session_id="two")
        raw, weights = raw_parameters(), torch.tensor([.2, .3], dtype=DT)
        objective = Objective([one, two])
        loss, results = objective.evaluate(raw, weights)
        for r in results:
            self.assertEqual(float(r["prior_long"][0]), .5)
        expected = sum(r["negative_log_likelihood"] for r in results)/sum(r["valid_trial_count"] for r in results)
        torch.testing.assert_close(loss, expected, rtol=0, atol=0)
        for role in ["validation", "test"]:
            with self.assertRaises(ValueError):
                Objective([replace(one, split_role=role)])
        with self.assertRaises(ValueError):
            Objective([one, one])


class FittingTests(unittest.TestCase):
    def setUp(self):
        self.o = Objective([session()])
        self.initial = Checkpoint(tuple(raw_parameters().tolist()), (.3, .3))
        self.candidates = {name: self.initial for name in ["action", "wsls", "dynamic"]}
        self.references = {name: replace(self.initial, weights=weights) for name, weights in
                           [("action", (1., 0.)), ("wsls", (0., 1.)), ("dynamic", (0., 0.))]}
        self.settings = FitSettings(tail_policy="report", maximum_cycles=2, grid_divisions=2,
            weight_steps=4, lapse_steps=2, action_steps=2, wsls_steps=2, dynamic_steps=2)

    def test_reference_guarantee_complete_checkpoints_and_monotone_cycles(self):
        original = {k: v.as_dict() for k, v in self.references.items()}
        result = fit(self.o, self.candidates, self.references, self.settings)
        self.assertTrue(result["reference_guarantee_passed"])
        self.assertLessEqual(result["recalculated_best_training_mean_nll"],
                             min(r["mean_nll"] for r in result["references"].values())+1e-12)
        losses = [v["fresh_mean_nll"] for v in result["visits"] if v["cycle"] > 0]
        self.assertTrue(all(b <= a+1e-12 for a, b in zip(losses, losses[1:])))
        self.assertEqual(original, {k: v.as_dict() for k, v in self.references.items()})
        point = Checkpoint.from_dict(result["best_checkpoint"])
        loss, _ = self.o.evaluate(point.raw_tensor(), point.weight_tensor())
        self.assertAlmostEqual(float(loss), result["recalculated_best_training_mean_nll"], places=12)
        json.dumps(result, allow_nan=False)

    def test_three_lapse_searches_then_exact_conditional_order(self):
        calls = []
        def weights(o, point, settings, *, initial_grid=False):
            calls.append(("weights", initial_grid, point))
            return point, {"block": "weights", "events": []}
        def block(o, point, name, settings):
            calls.append((name, False, point))
            return point, {"block": name, "events": []}
        settings = replace(self.settings, maximum_cycles=3, cycle_patience=4)
        with patch("m5_pure_joint_history_v1.fit.optimize_weights", side_effect=weights), \
             patch("m5_pure_joint_history_v1.fit.optimize_block", side_effect=block), \
             patch("m5_pure_joint_history_v1.fit.stationarity", return_value={"maximum": 0.}):
            result = fit(self.o, self.candidates, self.references, settings)
        self.assertEqual([c[0] for c in calls], ["weights"]*3+["lapse", "action", "wsls", "dynamic", "weights"]*3)
        self.assertEqual(sum(c[1] for c in calls), 3)
        self.assertEqual(result["initial_lapse_source"], "action")
        self.assertFalse(result["optimization_policy"]["final_joint_optimization"])
        self.assertEqual(result["termination_reason"], "maximum_cycles")
        self.assertFalse(result["converged"])

    def test_distinct_lapse_pairs_select_lowest_complete_initialization(self):
        candidates = dict(self.candidates)
        raw = list(self.initial.raw)
        raw[:2] = [2., -2.]
        candidates["wsls"] = replace(self.initial, raw=tuple(raw))
        result = fit(self.o, candidates, self.references, replace(self.settings, maximum_cycles=1))
        records = result["initial_lapse_candidates"]
        best = min(records, key=lambda r: r["mean_nll"])
        self.assertEqual(result["initial_lapse_source"], best["source"])
        self.assertEqual(result["initial_checkpoint"], best["checkpoint"])
        for record in records:
            self.assertEqual(record["checkpoint"]["raw"], candidates[record["source"]].as_dict()["raw"])
        self.assertEqual([v["initial_lapse_source"] for v in result["visits"][:3]], ["action", "wsls", "dynamic"])

    def test_slsqp_iteration_cap_and_unexpected_failures_are_distinguished(self):
        from types import SimpleNamespace
        for status in (9, 4, 8):
            result = SimpleNamespace(success=False, status=status, message="injected solver exit")
            with self.subTest(status=status), patch(
                    "m5_pure_joint_history_v1.fit.minimize", return_value=result):
                point, visit = optimize_weights(self.o, self.initial, self.settings)
            self.assertEqual(visit["solvers"][0]["solver_status"], status)
            self.assertEqual(visit["exception_message"] is None, status == 9)
            self.assertTrue(np.isfinite(float(self.o.evaluate(point.raw_tensor(), point.weight_tensor())[0])))
        with patch("m5_pure_joint_history_v1.fit.minimize",
                   return_value=SimpleNamespace(success=False, status=4, message="incompatible constraints")):
            result = fit(self.o, self.candidates, self.references, self.settings)
        self.assertEqual(result["termination_reason"], "optimization_evaluation_failed")
        self.assertIn("status=4", result["failures"][0]["exception_message"])
        self.assertTrue(result["reference_guarantee_passed"])

    def test_scipy_caught_patience_stop_is_expected_only_when_requested(self):
        from types import SimpleNamespace
        def solver(fun, base, **kwargs):
            try:
                for _ in range(self.settings.block_patience):
                    kwargs["callback"](base)
            except StopIteration:
                return SimpleNamespace(success=False, status=99, message="callback raised StopIteration")
            self.fail("Patience callback did not stop")
        with patch("m5_pure_joint_history_v1.fit.minimize", side_effect=solver):
            _, visit = optimize_weights(self.o, self.initial, self.settings)
        self.assertIsNone(visit["exception_message"])
        self.assertTrue(visit["solvers"][0]["patience_stop_requested"])
        self.assertEqual(visit["solvers"][0]["termination_reason"], "weight_nll_plateau")
        with patch("m5_pure_joint_history_v1.fit.minimize", return_value=SimpleNamespace(
                success=False, status=99, message="unrequested callback stop")):
            _, visit = optimize_weights(self.o, self.initial, self.settings)
        self.assertIn("status=99", visit["exception_message"])

    def test_zero_weight_skip_and_weight_reentry(self):
        corner = replace(self.initial, weights=(1., 0.))
        point, record = optimize_block(self.o, corner, "wsls", self.settings)
        self.assertEqual(point, corner)
        self.assertEqual(record["termination_reason"], "inactive_zero_weight")
        _, visit = optimize_weights(self.o, corner, self.settings, initial_grid=True)
        self.assertTrue(any(0 < e["checkpoint"]["weights"][1] < 1 for e in visit["events"]))
        self.assertEqual(visit["solvers"][0]["allocated_maximum_iterations"], self.settings.weight_steps)

    def test_each_initial_lapse_search_uses_full_66_point_grid(self):
        settings = replace(self.settings, maximum_cycles=1, grid_divisions=10, weight_steps=1)
        result = fit(self.o, self.candidates, self.references, settings)
        for visit in result["visits"][:3]:
            self.assertEqual(sum(e["label"] == "initial_grid" for e in visit["events"]), 66)
            self.assertTrue(all(e["checkpoint"]["raw"] == list(self.initial.raw) for e in visit["events"]))

    def test_identical_histories_allow_nonidentifiable_weights_without_failure(self):
        s = replace(session(), feedback_valid=torch.zeros(12, dtype=torch.bool))
        raw = raw_parameters()
        raw[2:4] = -1000.  # Exact floating-point alpha=0; both histories remain neutral.
        objective = Objective([s])
        point = Checkpoint(tuple(raw.tolist()), (.3, .3))
        _, result = optimize_weights(objective, point, self.settings, initial_grid=True)
        self.assertIsNone(result["exception_message"])
        values = [e["mean_nll"] for e in result["events"]]
        self.assertLess(max(values)-min(values), 1e-14)

    def test_flat_nll_with_large_gradient_is_not_convergence(self):
        def weights(o, point, settings, **kwargs):
            return point, {"block": "weights", "events": []}
        def block(o, point, name, settings):
            return point, {"block": name, "events": []}
        with patch("m5_pure_joint_history_v1.fit.optimize_weights", side_effect=weights), \
             patch("m5_pure_joint_history_v1.fit.optimize_block", side_effect=block), \
             patch("m5_pure_joint_history_v1.fit.stationarity", return_value={"maximum": 1.}):
            result = fit(self.o, self.candidates, self.references,
                         replace(self.settings, cycle_patience=1))
        self.assertEqual(result["termination_reason"], "nll_plateau_without_stationarity")
        self.assertFalse(result["converged"])

    def test_working_convergence_and_selected_reference_stationarity_are_separate(self):
        ranked = sorted(self.references.values(), key=lambda p: float(
            self.o.evaluate(p.raw_tensor(), p.weight_tensor())[0]))
        best, worst = ranked[0], ranked[-1]
        self.assertNotEqual(best, worst)
        def weights(o, point, settings, **kwargs):
            return point, {"block": "weights", "events": []}
        def block(o, point, name, settings):
            return point, {"block": name, "events": []}
        for selected_maximum in [0., 1.]:
            def gradient(o, point):
                return {"maximum": selected_maximum if point == best else 0.}
            candidates = {name: worst for name in self.candidates}
            with self.subTest(selected_maximum=selected_maximum), \
                 patch("m5_pure_joint_history_v1.fit.optimize_weights", side_effect=weights), \
                 patch("m5_pure_joint_history_v1.fit.optimize_block", side_effect=block), \
                 patch("m5_pure_joint_history_v1.fit.stationarity", side_effect=gradient):
                result = fit(self.o, candidates, self.references,
                             replace(self.settings, cycle_patience=1))
            self.assertTrue(result["working_run_converged"])
            self.assertEqual(result["selected_checkpoint_stationary"], selected_maximum == 0.)
            self.assertEqual(result["converged"], selected_maximum == 0.)
            self.assertTrue(result["selected_source"].startswith("reference:"))

    def test_block_visit_changes_only_its_coordinates(self):
        for block, indices in [("lapse", [0, 1]), ("action", [2]), ("wsls", [3]), ("dynamic", [4, 5, 6])]:
            point, record = optimize_block(self.o, self.initial, block, self.settings)
            self.assertFalse(record.get("exception_message"))
            self.assertEqual(point.weights, self.initial.weights)
            for i in set(range(7))-set(indices):
                self.assertEqual(point.raw[i], self.initial.raw[i])

    def test_failed_initial_search_at_each_candidate_is_visible(self):
        real = optimize_weights
        for failing in [1, 2, 3]:
            calls = 0
            def weights(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == failing:
                    raise RuntimeError("deliberate initialization failure")
                return real(*args, **kwargs)
            with self.subTest(failing=failing), patch("m5_pure_joint_history_v1.fit.optimize_weights", side_effect=weights):
                result = fit(self.o, self.candidates, self.references, self.settings)
            self.assertEqual(len(result["initial_lapse_candidates"]), failing)
            self.assertEqual(result["termination_reason"], "optimization_evaluation_failed")
            self.assertFalse(result["converged"])
            self.assertTrue(result["reference_guarantee_passed"])
            self.assertIn("deliberate initialization failure", result["failures"][0]["exception_message"])
            self.assertFalse(result["cycles"])
            json.dumps(result, allow_nan=False)

    def test_block_and_stationarity_failures_preserve_checkpoints(self):
        with patch("torch.optim.LBFGS.step", side_effect=RuntimeError("deliberate failure")):
            point, visit = optimize_block(self.o, self.initial, "lapse", self.settings)
        self.assertEqual(point, self.initial)
        self.assertIn("deliberate failure", visit["exception_message"])
        with patch("m5_pure_joint_history_v1.fit.stationarity", side_effect=RuntimeError("bad gradient")):
            result = fit(self.o, self.candidates, self.references, self.settings)
        self.assertFalse(result["converged"])
        self.assertTrue(result["failures"])
        json.dumps(result, allow_nan=False)

    def test_fresh_visit_verification_failure_keeps_journal_and_verified_checkpoint(self):
        for failing_visit in ["first_initial", "second_initial", "lapse"]:
            pending, searches = False, 0
            original_evaluate = self.o.evaluate
            def evaluate(*args, **kwargs):
                nonlocal pending
                if pending:
                    pending = False
                    raise RuntimeError("deliberate fresh verification failure")
                return original_evaluate(*args, **kwargs)
            def weights(*args, **kwargs):
                nonlocal pending, searches
                result = optimize_weights(*args, **kwargs)
                searches += 1
                pending = ((failing_visit == "first_initial" and searches == 1)
                           or (failing_visit == "second_initial" and searches == 2))
                return result
            def block(*args, **kwargs):
                nonlocal pending
                result = optimize_block(*args, **kwargs)
                pending = failing_visit == "lapse"
                return result
            journal = []
            with self.subTest(failing_visit=failing_visit), \
                 patch.object(self.o, "evaluate", side_effect=evaluate), \
                 patch("m5_pure_joint_history_v1.fit.optimize_weights", side_effect=weights), \
                 patch("m5_pure_joint_history_v1.fit.optimize_block", side_effect=block):
                result = fit(self.o, self.candidates, self.references, self.settings,
                             progress=lambda record: journal.append(record))
            self.assertEqual(result["termination_reason"], "optimization_evaluation_failed")
            self.assertFalse(result["converged"])
            failed = result["visits"][-1]
            self.assertIsNone(failed["fresh_mean_nll"])
            self.assertIn("attempted_checkpoint", failed)
            self.assertIn("deliberate fresh verification failure", failed["exception_message"])
            self.assertTrue(failed["events"])
            self.assertEqual(journal[-1]["latest_visit"], failed)
            self.assertTrue(result["reference_guarantee_passed"])
            if failing_visit == "first_initial":
                self.assertIsNone(result["initial_lapse_source"])
            json.dumps(result, allow_nan=False)

    def test_final_recalculation_failure_retains_last_verified_score_explicitly(self):
        pending, gradients = False, 0
        original_evaluate = self.o.evaluate
        def evaluate(*args, **kwargs):
            nonlocal pending
            if pending:
                pending = False
                raise RuntimeError("deliberate final verification failure")
            return original_evaluate(*args, **kwargs)
        def gradient(*args, **kwargs):
            nonlocal pending, gradients
            result = stationarity(*args, **kwargs)
            gradients += 1
            if gradients == 2:  # working-final stationarity precedes selected final evaluation.
                pending = True
            return result
        with patch.object(self.o, "evaluate", side_effect=evaluate), \
             patch("m5_pure_joint_history_v1.fit.stationarity", side_effect=gradient):
            result = fit(self.o, self.candidates, self.references,
                         replace(self.settings, maximum_cycles=1))
        self.assertFalse(result["final_training_nll_recalculation_passed"])
        self.assertFalse(result["converged"])
        self.assertEqual(result["termination_reason"], "optimization_evaluation_failed")
        self.assertEqual(result["failures"][-1]["stage"], "selected_final_evaluation")
        point = Checkpoint.from_dict(result["best_checkpoint"])
        verified, _ = original_evaluate(point.raw_tensor(), point.weight_tensor())
        self.assertAlmostEqual(float(verified), result["recalculated_best_training_mean_nll"], places=12)
        json.dumps(result, allow_nan=False)

    def test_failed_first_block_retains_chosen_lapse_candidate_not_last_search(self):
        points = []
        for lapse_logit in [-2., 0., 2.]:
            raw = list(self.initial.raw)
            raw[:2] = [lapse_logit, lapse_logit]
            points.append(replace(self.initial, raw=tuple(raw)))
        ranked = sorted(points, key=lambda p: float(self.o.evaluate(p.raw_tensor(), p.weight_tensor())[0]))
        candidates = dict(zip(["action", "wsls", "dynamic"], ranked, strict=True))
        pending = False
        original = self.o.evaluate
        def evaluate(*args, **kwargs):
            nonlocal pending
            if pending:
                pending = False
                raise RuntimeError("fresh lapse verification failed")
            return original(*args, **kwargs)
        def weights(o, point, settings, **kwargs):
            return point, {"block": "weights", "events": []}
        def block(o, point, name, settings):
            nonlocal pending
            pending = True
            return point, {"block": name, "events": []}
        with patch.object(self.o, "evaluate", side_effect=evaluate), \
             patch("m5_pure_joint_history_v1.fit.optimize_weights", side_effect=weights), \
             patch("m5_pure_joint_history_v1.fit.optimize_block", side_effect=block):
            result = fit(self.o, candidates, self.references, self.settings)
        self.assertEqual(result["initial_lapse_source"], "action")
        self.assertEqual(result["working_checkpoint"], ranked[0].as_dict())
        self.assertEqual(result["termination_reason"], "optimization_evaluation_failed")

    def test_nonfinite_stationarity_rejected_and_tail_report_policy(self):
        from m5_pure_joint_history_v1.fit import eligible
        with patch("torch.autograd.grad", return_value=(torch.zeros(7, dtype=DT), torch.full((2,), float("nan"), dtype=DT))):
            with self.assertRaisesRegex(FloatingPointError, "Non-finite"):
                stationarity(self.o, self.initial)
        _, results = self.o.evaluate(self.initial.raw_tensor(), self.initial.weight_tensor())
        self.assertTrue(eligible(self.initial, results, replace(self.settings, maximum_mean_tail_probability=0.)))

    def test_allocation_diagnostics_do_not_select_or_change_parameters(self):
        before = self.initial.as_dict()
        diagnostic, transfers = allocation_diagnostics(self.o, self.initial, divisions=2)
        self.assertEqual(len(diagnostic["pairs"]), 3)
        self.assertEqual(len(transfers), 9)
        self.assertIn("not_profile_likelihood", diagnostic["method"])
        self.assertEqual(before, self.initial.as_dict())


class RegistryTests(unittest.TestCase):
    def test_all_subject_configs_and_defaults(self):
        for suffix in ["", "_mc06", "_mc07", "_yh24lg"]:
            r = load_registry(ROOT/"config"/("m5_pure_joint_dynamic_wslsHist_action_hist_v1"+suffix+".json"))
            self.assertEqual(set(r.sources), {"action", "wsls", "dynamic"})
            self.assertEqual(r.fit_settings.maximum_cycles, 100)
            self.assertEqual(r.fit_settings.lapse_steps, 40)
            self.assertEqual(r.fit_settings.tail_policy, "report")
            self.assertEqual(r.unconverged_source_policy, "flag_and_use")


if __name__ == "__main__":
    unittest.main()
