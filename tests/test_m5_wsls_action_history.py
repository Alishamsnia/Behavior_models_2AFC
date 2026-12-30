"""Scientific and fitting regression tests for the additive M5 family."""

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from m0_sensory_v1.model.m1_session import M1SessionTrials
from m0_sensory_v1.model.parameters import decode_raw_parameters
from m0_sensory_v1.model.session import SessionTrials, evaluate_session
from m0_sensory_v1.registry import load_model_registry
from m1_action_kernel_v1.parameters import decode_m1_action_kernel_raw_parameters
from m1_action_kernel_v1.session import evaluate_m1_action_kernel_session
from m1_stimulus_kernel_v1.parameters import decode_m1_stimulus_kernel_raw_parameters
from m1_stimulus_kernel_v1.session import evaluate_m1_stimulus_kernel_session
from m5_wsls_action_history_v1.analysis import allocation_diagnostics, predictions_for_frames
from m5_wsls_action_history_v1.fit import FitSettings, fit, optimize_block, optimize_weights, stationarity
from m5_wsls_action_history_v1.model import ModelSettings, Objective, delta_history, histories, readout
from m5_wsls_action_history_v1.parameters import Checkpoint, decode, encode, validate_weights
from m5_wsls_action_history_v1.registry import load_registry

torch.set_num_threads(1)
DT = torch.float64


def raw_parameters():
    return encode(torch.tensor([.04, .55, .08, .12, 1.1, -.7, -1.1], dtype=DT))


def session(length=12, role="train", session_id="session"):
    # Deterministic fixtures with errors, omissions, missing feedback, and a
    # recorded choice on an invalid-duration row. No random starts or draws.
    category = torch.tensor(([0., 1., 1., 0., 0., 1.] * (length//6+1))[:length], dtype=DT)
    choices = category.clone()
    choices[2::5] = 1-choices[2::5]
    choices[4::9] = torch.nan
    duration = torch.where(category == 1, 1.9, .6).to(DT)
    duration[3] = torch.nan
    feedback = torch.ones(length, dtype=torch.bool)
    feedback[1::7] = False
    return M1SessionTrials("mouse", session_id, duration, choices, category, feedback, role)


class ScientificTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = load_model_registry()
        cls.moments = cls.registry.task_moments

    def test_coordinate_roundtrip_and_interval(self):
        raw = raw_parameters()
        torch.testing.assert_close(encode(decode(raw).as_tensor()), raw, rtol=1e-13, atol=1e-13)
        for weights in [(1.,), (0.,), (.2,)]:
            validate_weights(torch.tensor(weights, dtype=DT))
        for weights in [(-.1,), (1.1,), (float("nan"),), (.2, .3)]:
            with self.assertRaises(ValueError):
                validate_weights(torch.tensor(weights, dtype=DT))

    def test_exact_standalone_boundaries(self):
        s = session(80)
        raw = raw_parameters()
        o = Objective([s], self.moments)
        source_raw = {"action": torch.cat((raw[:5], raw[5:6])),
                      "wsls": torch.cat((raw[:5], raw[6:7]))}
        expected = {
            "action": evaluate_m1_action_kernel_session(s,
                decode_m1_action_kernel_raw_parameters(source_raw["action"]), self.moments),
            "wsls": evaluate_m1_stimulus_kernel_session(s,
                decode_m1_stimulus_kernel_raw_parameters(source_raw["wsls"]), self.moments),
            "sensory": evaluate_session(SessionTrials(s.mouse_id, s.session_id, s.duration_s,
                s.category_long, s.choice_long, s.split_role), decode_raw_parameters(raw[:5]), self.moments)}
        for name, weights in [("action", (1.,)), ("wsls", (0.,)), ("sensory", (.3,))]:
            _, results = o.evaluate(raw, torch.tensor(weights, dtype=DT),
                                    mode="sensory_only" if name == "sensory" else "joint")
            result, reference = results[0], expected[name]
            torch.testing.assert_close(result["negative_log_likelihood"], reference.negative_log_likelihood,
                                       rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(result["probability_long"], reference.predictions.probability_long,
                                       rtol=1e-12, atol=1e-12, equal_nan=True)

    def test_history_gates_and_independent_recursive_reference(self):
        s = session()
        for driver, alpha in [("action", .25), ("wsls", .4)]:
            actual = delta_history(s, torch.tensor(alpha, dtype=DT), driver=driver)
            expected, current = [], .5
            signal = s.choice_long.tolist() if driver == "action" else s.category_long.tolist()
            gate = [x in (0., 1.) for x in signal] if driver == "action" else s.feedback_valid.tolist()
            for value, update in zip(signal, gate, strict=True):
                expected.append(current)
                if update:
                    current += alpha*(value-current)
            torch.testing.assert_close(actual, torch.tensor(expected, dtype=DT), rtol=0, atol=1e-15)
        # An invalid duration does not suppress an otherwise observed action.
        self.assertTrue(torch.isnan(s.duration_s[3]))
        action = delta_history(s, torch.tensor(.25, dtype=DT), driver="action")
        self.assertNotEqual(float(action[3]), float(action[4]))

    def test_matches_full_m5_at_zero_dynamic_weight(self):
        from m5_joint_history_v1.model import Objective as FullObjective
        from m5_joint_history_v1.parameters import encode as full_encode
        s = session(80)
        raw = raw_parameters()
        full_raw = full_encode(torch.cat((decode(raw).as_tensor(),
                                         torch.tensor([-3., 1.2, .07], dtype=DT))))
        pair = Objective([s], self.moments)
        full = FullObjective([s], self.moments)
        for weight in (0., .25, .5, 1.):
            loss, results = pair.evaluate(raw, torch.tensor([weight], dtype=DT))
            full_loss, full_results = full.evaluate(full_raw,
                torch.tensor([weight, 1-weight], dtype=DT))
            torch.testing.assert_close(loss, full_loss, rtol=1e-13, atol=1e-13)
            torch.testing.assert_close(results[0]["probability_long"],
                full_results[0]["probability_long"], rtol=1e-13, atol=1e-13, equal_nan=True)

    def test_identical_histories_are_independent_of_weight(self):
        s = session()
        s = replace(s, choice_long=s.category_long.clone(),
                    feedback_valid=torch.ones_like(s.feedback_valid))
        raw = raw_parameters()
        raw[6] = raw[5]
        o = Objective([s], self.moments)
        scores = [o.evaluate(raw, torch.tensor([w], dtype=DT))[0] for w in (0., .5, 1.)]
        torch.testing.assert_close(scores[0], scores[1], rtol=0, atol=1e-14)
        torch.testing.assert_close(scores[1], scores[2], rtol=0, atol=1e-14)

    def test_saturated_learning_logits_remain_finite(self):
        raw = raw_parameters()
        raw[5], raw[6] = -1000., 1000.
        o = Objective([session()], self.moments)
        result = stationarity(o, Checkpoint(tuple(raw.tolist()), (.5,)))
        self.assertTrue(np.isfinite(result["maximum"]))
        self.assertEqual(result["alpha_saturated"], [True, True])

    def test_no_current_trial_history_leakage(self):
        s = session()
        raw = raw_parameters()
        before = histories(s, decode(raw), ModelSettings())
        changed_choice = s.choice_long.clone()
        changed_choice[2] = 1-changed_choice[2]
        after = histories(replace(s, choice_long=changed_choice), decode(raw), ModelSettings())
        torch.testing.assert_close(before.action[:3], after.action[:3], rtol=0, atol=0)
        self.assertNotEqual(float(before.action[3]), float(after.action[3]))
        torch.testing.assert_close(before.wsls, after.wsls, rtol=0, atol=0)
        changed_category = s.category_long.clone()
        changed_category[2] = 1-changed_category[2]
        after = histories(replace(s, category_long=changed_category), decode(raw), ModelSettings())
        torch.testing.assert_close(before.wsls[:3], after.wsls[:3], rtol=0, atol=0)
        self.assertNotEqual(float(before.wsls[3]), float(after.wsls[3]))

    def test_all_eight_gradients_against_finite_differences(self):
        o = Objective([session()], self.moments)
        raw = raw_parameters().requires_grad_(True)
        weights = torch.tensor([.35], dtype=DT, requires_grad=True)
        loss, _ = o.evaluate(raw, weights)
        gradients = torch.autograd.grad(loss, (raw, weights))
        vector = torch.cat((raw.detach(), weights.detach()))
        differences = []
        for index in range(8):
            step = torch.zeros_like(vector)
            step[index] = 1e-5
            plus, _ = o.evaluate((vector+step)[:7], (vector+step)[7:])
            minus, _ = o.evaluate((vector-step)[:7], (vector-step)[7:])
            differences.append(float((plus-minus)/2e-5))
        torch.testing.assert_close(torch.cat(gradients), torch.tensor(differences, dtype=DT),
                                   rtol=2e-4, atol=1e-7)

    def test_fixed_cache_matches_full_replay_for_each_block(self):
        o = Objective([session()], self.moments)
        raw = raw_parameters()
        cache = o.cache(raw)
        weights = torch.tensor([.35], dtype=DT)
        indices = {"sensory": 0, "action": 5, "wsls": 6}
        for block, index in indices.items():
            candidate = raw.clone()
            candidate[index] += .03
            candidate.requires_grad_(True)
            full, _ = o.evaluate(candidate, weights)
            cached, _ = o.evaluate(candidate, weights, cache=cache,
                                   active=None if block == "sensory" else block)
            torch.testing.assert_close(full, cached, rtol=1e-13, atol=1e-13)
            g_full, = torch.autograd.grad(full, candidate, retain_graph=True)
            g_cached, = torch.autograd.grad(cached, candidate)
            torch.testing.assert_close(g_full[index], g_cached[index], rtol=1e-12, atol=1e-12)

    def test_session_resets_and_role_guards(self):
        one, two = session(session_id="one"), session(session_id="two")
        raw, w = raw_parameters(), torch.tensor([.2], dtype=DT)
        o = Objective([one, two], self.moments)
        _, results = o.evaluate(raw, w)
        self.assertEqual(float(results[0]["prior_long"][0]), .5)
        self.assertEqual(float(results[1]["prior_long"][0]), .5)
        for role in ("validation", "test"):
            with self.assertRaises(ValueError):
                Objective([replace(one, split_role=role)], self.moments)
        with self.assertRaises(ValueError):
            Objective([replace(one, split_role="test")], self.moments, required_role="test")
        with self.assertRaises(ValueError):
            Objective([one, one], self.moments)


class FittingTests(unittest.TestCase):
    def test_interval_stationarity_at_both_endpoints(self):
        objective = Objective([session()], load_model_registry().task_moments)
        raw = tuple(raw_parameters().tolist())
        # Correct KKT signs: positive derivative at zero, negative at one.
        for weight, gradient, expected in [(0., 2., 0.), (1., -2., 0.),
                                           (0., -2., 1.), (1., 2., 1.)]:
            with self.subTest(weight=weight, gradient=gradient), patch(
                    "torch.autograd.grad", return_value=(torch.zeros(7, dtype=DT),
                                                         torch.tensor([gradient], dtype=DT))):
                result = stationarity(objective, Checkpoint(raw, (weight,)))
            self.assertEqual(result["weight_projected_gradient_max_abs"], expected)

    def setUp(self):
        self.o = Objective([session()], load_model_registry().task_moments)
        self.initial = Checkpoint(tuple(raw_parameters().tolist()), (.3,))
        self.settings = FitSettings(maximum_cycles=2, grid_divisions=2,
                                    weight_steps=4, sensory_steps=2, action_steps=2,
                                    wsls_steps=2)

    def test_fit_rejects_explicit_validation_objective_before_evaluation(self):
        objective = Objective([session(role="validation")], self.o.moments,
                              required_role="validation")
        with patch.object(objective, "evaluate") as evaluate:
            with self.assertRaisesRegex(ValueError, "training-only"):
                fit(objective, self.initial, {"reference": self.initial}, self.settings)
        evaluate.assert_not_called()

    def test_fallback_and_all_accepted_visits_are_monotone(self):
        refs = {name: replace(self.initial, weights=weights)
                for name, weights in [("action", (1.,)), ("wsls", (0.,))]}
        refs["sensory"] = replace(self.initial, mode="sensory_only")
        result = fit(self.o, self.initial, refs, self.settings)
        self.assertLessEqual(result["recalculated_best_training_mean_nll"],
                             min(r["mean_nll"] for r in result["references"].values())+1e-12)
        accepted = [v["fresh_mean_nll"] for v in result["visits"]]
        self.assertTrue(all(b <= a+1e-12 for a, b in zip(accepted, accepted[1:])))
        point = Checkpoint.from_dict(result["best_checkpoint"])
        loss, _ = self.o.evaluate(point.raw_tensor(), point.weight_tensor(), mode=point.mode)
        self.assertAlmostEqual(float(loss), result["recalculated_best_training_mean_nll"], places=12)
        json.dumps(result, allow_nan=False)

    def test_zero_weight_skips_history_block_but_weights_can_reenter(self):
        corner = replace(self.initial, weights=(1.,))
        point, record = optimize_block(self.o, corner, "wsls", self.settings)
        self.assertEqual(point, corner)
        self.assertEqual(record["termination_reason"], "inactive_zero_weight")
        _, weight_record = optimize_weights(self.o, corner, self.settings, initial_grid=True)
        self.assertTrue(any(0 < e["checkpoint"]["weights"][0] < 1 for e in weight_record["events"]))
        self.assertLessEqual(sum(s["iterations"] for s in weight_record["solvers"]), self.settings.weight_steps)

    def test_plateau_is_distinct_from_stationarity_and_maximum_cycles(self):
        refs = {"action": replace(self.initial, weights=(1.,))}
        result = fit(self.o, self.initial, refs, replace(self.settings, maximum_cycles=1))
        self.assertEqual(result["termination_reason"], "maximum_cycles")
        self.assertFalse(result["converged"])
        diagnostic = stationarity(self.o, self.initial)
        self.assertTrue(np.isfinite(diagnostic["maximum"]))

    def test_failed_optimizer_retains_full_checkpoint_and_reports_failure(self):
        with patch("torch.optim.LBFGS.step", side_effect=RuntimeError("deliberate test failure")):
            point, record = optimize_block(self.o, self.initial, "sensory", self.settings)
        self.assertEqual(point, self.initial)
        self.assertEqual(record["termination_reason"], "block_evaluation_failed")
        self.assertIn("deliberate test failure", record["exception_message"])

    def test_weight_failure_returns_best_valid_checkpoint(self):
        refs = {"action": replace(self.initial, weights=(1.,))}
        with patch("m5_wsls_action_history_v1.fit.minimize", side_effect=RuntimeError("weight failure")):
            result = fit(self.o, self.initial, refs, self.settings)
        self.assertEqual(result["termination_reason"], "optimization_evaluation_failed")
        self.assertFalse(result["converged"])
        self.assertTrue(result["reference_guarantee_passed"])
        self.assertIn("weight failure", result["failures"][0]["exception_message"])
        self.assertLessEqual(result["recalculated_best_training_mean_nll"],
                             result["best_reference_training_mean_nll"]+1e-12)

    def test_grid_failure_retains_earlier_improvement(self):
        from types import SimpleNamespace
        class GridObjective:
            evaluations = 0
            sessions = (session(),)
            def cache(self, raw):
                return ()
            def evaluate(self, raw, weights, **kwargs):
                self.evaluations += 1
                if tuple(weights.tolist()) == (.5,):
                    raise RuntimeError("later grid failure")
                return 1+weights.sum(), [{"negative_log_likelihood": torch.tensor(1.)}]
        with patch("m5_wsls_action_history_v1.fit.stationarity", return_value={"maximum": 0.}):
            result = fit(GridObjective(), self.initial,
                         {"reference": replace(self.initial, weights=(1.,))}, self.settings)
        self.assertEqual(result["recalculated_best_training_mean_nll"], 1.)
        self.assertEqual(result["termination_reason"], "optimization_evaluation_failed")
        self.assertTrue(result["visits"][0]["events"])

    def test_block_setup_failure_returns_protected_result(self):
        for target in ("cache", "optimizer"):
            context = (patch.object(self.o, "cache", side_effect=RuntimeError("setup failure"))
                       if target == "cache" else
                       patch("torch.optim.LBFGS", side_effect=RuntimeError("setup failure")))
            with self.subTest(target=target), context:
                result = fit(self.o, self.initial, {"reference": self.initial},
                             self.settings, initialize_weights=False)
            self.assertEqual(result["termination_reason"], "optimization_evaluation_failed")
            self.assertTrue(result["reference_guarantee_passed"])
            self.assertFalse(result["converged"])

    def test_finite_weight_improvement_survives_nonfinite_gradient(self):
        from types import SimpleNamespace
        class BadGradient(torch.autograd.Function):
            @staticmethod
            def forward(ctx, weights):
                return ((weights-.4)**2).sum()
            @staticmethod
            def backward(ctx, upstream):
                return torch.full((1,), float("nan"), dtype=DT)
        class WeightObjective:
            def cache(self, raw):
                return ()
            def evaluate(self, raw, weights, **kwargs):
                return BadGradient.apply(weights), [{"negative_log_likelihood": torch.tensor(1.)}]
        def solver(fun, *args, **kwargs):
            fun(np.array([.4]))
        with patch("m5_wsls_action_history_v1.fit.minimize", side_effect=solver):
            point, record = optimize_weights(WeightObjective(), self.initial, self.settings)
        self.assertEqual(point.weights, (.4,))
        self.assertEqual(record["best_mean_nll"], 0.)
        self.assertIn("Non-finite weight gradient", record["exception_message"])

    def test_finite_sensory_improvement_survives_backward_failure(self):
        def value(point):
            return float(self.o.evaluate(point.raw_tensor(), point.weight_tensor())[0])
        candidates = []
        for index in range(5):
            for offset in (-1., -.1, .1, 1.):
                raw = list(self.initial.raw)
                raw[index] += offset
                candidates.append(replace(self.initial, raw=tuple(raw)))
        best = min(candidates, key=value)
        self.assertLess(value(best), value(self.initial))
        def step(optimizer, closure):
            with torch.no_grad():
                optimizer.param_groups[0]["params"][0].copy_(best.raw_tensor()[:5])
            return closure()
        with patch("torch.optim.LBFGS.step", new=step), patch(
                "torch.Tensor.backward", side_effect=RuntimeError("backward failure")):
            point, record = optimize_block(self.o, self.initial, "sensory", self.settings)
        self.assertEqual(point, best)
        self.assertIn("backward failure", record["exception_message"])
        self.assertEqual(len(record["events"]), 1)

    def test_stationarity_rejects_nonfinite_weight_gradient(self):
        for invalid in (float("nan"), float("inf")):
            with self.subTest(invalid=invalid), patch(
                    "torch.autograd.grad", return_value=(torch.zeros(7, dtype=DT),
                                                         torch.full((1,), invalid, dtype=DT))):
                with self.assertRaisesRegex(FloatingPointError, "Non-finite"):
                    stationarity(self.o, self.initial)

    def test_gradient_failure_preserves_returned_fit(self):
        refs = {"action": replace(self.initial, weights=(1.,))}
        with patch("m5_wsls_action_history_v1.fit.stationarity", side_effect=RuntimeError("gradient failure")):
            result = fit(self.o, self.initial, refs, self.settings)
        self.assertFalse(result["converged"])
        self.assertIsNone(result["selected_checkpoint_stationarity"]["maximum"])
        self.assertTrue(result["reference_guarantee_passed"])
        json.dumps(result, allow_nan=False)

    def test_main_weight_solve_receives_entire_budget(self):
        _, record = optimize_weights(self.o, self.initial, self.settings)
        self.assertEqual(len(record["solvers"]), 1)
        self.assertEqual(record["solvers"][0]["allocated_maximum_iterations"], self.settings.weight_steps)

    def test_repeated_conditional_policy_has_one_initialization_and_no_joint_finish(self):
        calls = []
        def weights(objective, point, settings, *, initial_grid=False):
            calls.append(("weights", initial_grid, point))
            return point, {"block": "weights", "events": []}
        def block(objective, point, name, settings):
            calls.append((name, False, point))
            return point, {"block": name, "events": []}
        # Suppress plateau stopping to exercise the full agreed cycle cap.
        settings = replace(self.settings, maximum_cycles=100, cycle_patience=101)
        with patch("m5_wsls_action_history_v1.fit.optimize_weights", side_effect=weights), \
             patch("m5_wsls_action_history_v1.fit.optimize_block", side_effect=block), \
             patch("m5_wsls_action_history_v1.fit.stationarity", return_value={"maximum": 0.}):
            result = fit(self.o, self.initial, {"reference": self.initial}, settings)
        self.assertEqual([c[0] for c in calls],
                         ["weights"]+["sensory", "action", "wsls", "weights"]*100)
        self.assertEqual(sum(c[1] for c in calls), 1)
        self.assertTrue(all(c[2] == self.initial for c in calls))
        self.assertEqual(len(result["cycles"]), 100)
        self.assertEqual(result["termination_reason"], "maximum_cycles")
        self.assertFalse(result["optimization_policy"]["final_joint_optimization"])
        self.assertEqual(FitSettings().maximum_cycles, 100)

    def test_closing_weight_improvement_prevents_early_cycle_stop(self):
        points = [replace(self.initial, weights=w) for w in [(0.,), (1.,), (0.,)]]
        ranked = sorted(points, key=lambda p: float(self.o.evaluate(p.raw_tensor(), p.weight_tensor())[0]))
        best, worst = ranked[0], ranked[-1]
        def block(o, point, name, settings):
            return point, {"block": name, "events": []}
        def weights(o, point, settings, **kwargs):
            return best, {"block": "weights", "events": []}
        with patch("m5_wsls_action_history_v1.fit.optimize_block", side_effect=block), \
             patch("m5_wsls_action_history_v1.fit.optimize_weights", side_effect=weights), \
             patch("m5_wsls_action_history_v1.fit.stationarity", return_value={"maximum": 0.}):
            result = fit(self.o, worst, {"reference": worst},
                         replace(self.settings, maximum_cycles=3, cycle_patience=1), initialize_weights=False)
        self.assertEqual(len(result["cycles"]), 2)
        self.assertGreater(result["cycles"][0]["improvement"], self.settings.improvement_tolerance)

    def test_sensory_fallback_allocation_is_not_applicable(self):
        diagnostics, transfers = allocation_diagnostics(self.o, replace(self.initial, mode="sensory_only"))
        self.assertEqual(diagnostics["method"], "not_applicable")
        self.assertTrue(transfers.empty)

    def test_allocation_diagnostics_are_fixed_parameter_only(self):
        diagnostics, transfers = allocation_diagnostics(self.o, self.initial, divisions=2)
        self.assertEqual(len(diagnostics["pairs"]), 1)
        self.assertEqual(len(transfers), 3)
        self.assertIn("not_profile_likelihood", diagnostics["method"])


class RegistryAndCLITests(unittest.TestCase):
    def test_all_subject_registries_load_and_match_user_policies(self):
        for suffix in ("", "_mc06", "_mc07", "_yh24lg"):
            registry = load_registry(ROOT/"config"/("m5_joint_wslsHist_action_hist_v1"+suffix+".json"))
            self.assertEqual(registry.fit_settings.maximum_cycles, 100)
            self.assertEqual(registry.fit_settings.cycle_patience, 3)
            self.assertTrue(registry.include_sensory_reference)
            self.assertEqual(set(registry.sources), {"sensory", "action", "wsls"})
            self.assertEqual(registry.unconverged_source_policy, "flag_and_use")

    def test_runner_cli_and_strict_atomic_checkpoint(self):
        path = ROOT/"scripts/run_m5_joint_wslsHist_action_hist_sliding_window.py"
        spec = importlib.util.spec_from_file_location("m5_runner", path)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        args = runner.parse_args(["--raw-data-root", "/data", "--registry", "/registry",
                                  "--window-id", "2", "--window-limit", "1"])
        self.assertEqual(args.window_id, [2])
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/"checkpoint.json"
            runner.atomic_json({"valid": True}, output)
            with self.assertRaises(ValueError):
                runner.atomic_json({"invalid": float("nan")}, output)
            self.assertEqual(json.loads(output.read_text()), {"valid": True})


if __name__ == "__main__":
    unittest.main()
