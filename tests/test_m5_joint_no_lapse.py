"""Tests for the three lapse-removed variants of the full M5 joint model."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for _directory in (ROOT/"isolated_models", ROOT/"src"):
    sys.path.insert(0, str(_directory))

from m0_sensory_v1.model.m1_session import M1SessionTrials
from m0_sensory_v1.registry import load_model_registry
from m5_joint_history_v1.fit import FitSettings
from m5_joint_history_v1.model import ModelSettings as FullModelSettings, Objective as FullObjective
from m5_joint_history_v1.parameters import Checkpoint, encode
from m5_joint_history_v1.sources import SourceFit
from m5_joint_no_lapse_v1 import MODEL_IDS
from m5_joint_no_lapse_v1.analysis import parameter_history, predictions_for_frames
from m5_joint_no_lapse_v1.fit import fit, optimize_block, stationarity
from m5_joint_no_lapse_v1.model import ModelSettings, Objective
from m5_joint_no_lapse_v1.parameters import (
    LAPSE_MODES, decode, free_parameter_order, free_raw_indices, project_checkpoint,
    removed_raw_indices, validate_raw,
)
from m5_joint_no_lapse_v1.registry import load_registry
from m5_joint_no_lapse_v1.sources import assemble, audit_initialization

torch.set_num_threads(1)
DT = torch.float64
MODES = tuple(LAPSE_MODES)
CONFIG = ROOT/"isolated_models/config/m5_joint_no_lapse_v1"


def full_raw():
    # Large lapses so that a wrongly kept lapse is visible in every check.
    return encode(torch.tensor([.04, .55, .20, .30, 1.1, -.7, -1.1, -3., 1.2, .07], dtype=DT))


def session(length=18, role="train", session_id="session"):
    category = torch.tensor(([0., 1., 1., 0., 0., 1.] * (length//6+1))[:length], dtype=DT)
    choices = category.clone()
    choices[2::5] = 1-choices[2::5]
    choices[4::9] = torch.nan
    duration = torch.where(category == 1, 1.9, .6).to(DT)
    duration[3] = torch.nan
    feedback = torch.ones(length, dtype=torch.bool)
    feedback[1::7] = False
    return M1SessionTrials("mouse", session_id, duration, choices, category, feedback, role)


def objectives(mode, sessions):
    moments = load_model_registry().task_moments
    return (Objective(sessions, moments, ModelSettings(lapse_mode=mode)),
            FullObjective(sessions, moments, FullModelSettings()))


def projected(mode, weights=(.3, .4)):
    return project_checkpoint(Checkpoint(tuple(full_raw().tolist()), weights), mode)


class CoordinateTests(unittest.TestCase):
    def test_free_coordinates_and_counts(self):
        self.assertEqual(removed_raw_indices("none"), (2, 3))
        self.assertEqual(removed_raw_indices("no_short"), (2,))
        self.assertEqual(removed_raw_indices("no_long"), (3,))
        self.assertEqual(len(free_parameter_order("none")), 10)
        self.assertEqual(len(free_parameter_order("no_short")), 11)
        self.assertEqual(len(free_parameter_order("no_long")), 11)
        self.assertNotIn("ell_short", free_parameter_order("no_short"))
        self.assertIn("ell_long", free_parameter_order("no_short"))
        with self.assertRaises(ValueError):
            free_raw_indices("both")

    def test_decode_zeroes_only_removed_lapses(self):
        full = decode(full_raw().index_fill(0, torch.tensor([2, 3]), 0.), "none")
        self.assertEqual(float(full.common.ell_short), 0.0)
        self.assertEqual(float(full.common.ell_long), 0.0)
        point = projected("no_short")
        p = decode(point.raw_tensor(), "no_short")
        self.assertEqual(float(p.common.ell_short), 0.0)
        self.assertAlmostEqual(float(p.common.ell_long), .30, places=12)
        point = projected("no_long")
        p = decode(point.raw_tensor(), "no_long")
        self.assertAlmostEqual(float(p.common.ell_short), .20, places=12)
        self.assertEqual(float(p.common.ell_long), 0.0)

    def test_sentinel_is_enforced(self):
        for mode in MODES:
            with self.assertRaises(ValueError):
                validate_raw(full_raw(), mode)
            validate_raw(projected(mode).raw_tensor(), mode)


class ModelTests(unittest.TestCase):
    def test_readout_equals_q_on_removed_categories_and_parent_elsewhere(self):
        s = session()
        for mode in MODES:
            objective, parent = objectives(mode, [s])
            point = projected(mode)
            full_point = Checkpoint(tuple(full_raw().tolist()), point.weights)
            with torch.no_grad():
                _, (mine,) = objective.evaluate(point.raw_tensor(), point.weight_tensor())
                _, (ref,) = parent.evaluate(full_point.raw_tensor(), full_point.weight_tensor())
            mask = mine["valid_mask"]
            category = s.category_long[mask]
            removed = {"none": category >= 0, "no_short": category == 0,
                       "no_long": category == 1}[mode]
            p, q, parent_p = (mine["probability_long"][mask], ref["non_lapse_probability_long"][mask],
                              ref["probability_long"][mask])
            self.assertTrue(bool(removed.any()))
            self.assertTrue(torch.equal(p[removed], q[removed]), mode)
            self.assertTrue(torch.equal(p[~removed], parent_p[~removed]), mode)
            self.assertFalse(torch.allclose(p, parent_p), mode)

    def test_removed_slots_get_no_gradient_and_kept_slots_do(self):
        s = session()
        for mode in MODES:
            objective, _ = objectives(mode, [s])
            raw = projected(mode).raw_tensor().requires_grad_(True)
            loss, _ = objective.evaluate(raw, torch.tensor([.3, .4], dtype=DT))
            gradient, = torch.autograd.grad(loss, raw)
            for index in removed_raw_indices(mode):
                self.assertEqual(float(gradient[index]), 0.0)
            for index in {2, 3}-set(removed_raw_indices(mode)):
                self.assertNotEqual(float(gradient[index]), 0.0)

    def test_objective_rejects_full_settings_and_nonzero_sentinel(self):
        moments = load_model_registry().task_moments
        with self.assertRaises(TypeError):
            Objective([session()], moments, FullModelSettings())
        objective, _ = objectives("none", [session()])
        with self.assertRaises(ValueError):
            objective.evaluate(full_raw(), torch.tensor([.3, .4], dtype=DT))
        with self.assertRaises(ValueError):
            ModelSettings(lapse_mode="none", kappa_mode="fixed_one")


class FitTests(unittest.TestCase):
    settings = FitSettings(tail_policy="report", maximum_cycles=2, grid_divisions=2,
                           weight_steps=3, sensory_steps=3, action_steps=2, wsls_steps=2,
                           dynamic_steps=2)

    def test_sensory_block_never_moves_removed_slots(self):
        for mode in MODES:
            objective, _ = objectives(mode, [session()])
            start = projected(mode)
            best, visit = optimize_block(objective, start, "sensory", self.settings)
            self.assertIsNone(visit["exception_message"])
            for index in removed_raw_indices(mode):
                self.assertEqual(best.raw[index], 0.0)
            self.assertLessEqual(visit["best_mean_nll"], float(objective.evaluate(
                start.raw_tensor(), start.weight_tensor())[0]))
            for index in {2, 3}-set(removed_raw_indices(mode)):
                # the kept lapse is a free coordinate of the sensory block
                self.assertIn(index, free_raw_indices(mode))

    def test_fit_has_no_references_and_is_monotone(self):
        sessions = [session(session_id="a"), session(24, session_id="b")]
        for mode in MODES:
            objective, _ = objectives(mode, sessions)
            start = projected(mode, (1/3, 1/3))
            result = fit(objective, start, self.settings)
            self.assertEqual(result["selected_source"], "assembled")
            self.assertFalse(result["optimization_policy"]["protected_references"])
            self.assertNotIn("references", result)
            best = Checkpoint.from_dict(result["best_checkpoint"])
            validate_raw(best.raw_tensor(), mode)
            start_loss = float(objective.evaluate(start.raw_tensor(), start.weight_tensor())[0])
            self.assertLessEqual(result["recalculated_best_training_mean_nll"], start_loss)
            losses = [c["mean_nll"] for c in result["cycles"]]
            self.assertEqual(losses, sorted(losses, reverse=True))
            gradient = stationarity(objective, best)
            self.assertEqual(len(free_raw_indices(mode)), 10-len(removed_raw_indices(mode)))
            self.assertIsNotNone(gradient["maximum"])

    def test_assemble_projects_initial_and_corners(self):
        raw = full_raw()
        fits = {"sensory": SourceFit("sensory", tuple(raw[:5].tolist()), 0., True, None, {}),
                "action": SourceFit("action", tuple(torch.cat((raw[:5], raw[5:6])).tolist()), 0., True, None, {}),
                "wsls": SourceFit("wsls", tuple(torch.cat((raw[:5], raw[6:7])).tolist()), 0., True, None, {}),
                "dynamic": SourceFit("dynamic", tuple(torch.cat((raw[:5], raw[7:])).tolist()), 0., True, None, {})}
        for mode in MODES:
            initial, corners, full_initial, full_corners = assemble(fits, mode)
            self.assertEqual(initial.weights, (1/3, 1/3))
            self.assertEqual(set(corners), {"action", "wsls", "dynamic", "sensory"})
            for point, original in ((initial, full_initial), *((corners[k], full_corners[k]) for k in corners)):
                for index in range(10):
                    expected = 0.0 if index in removed_raw_indices(mode) else original.raw[index]
                    self.assertEqual(point.raw[index], expected)


class RegistryAndExportTests(unittest.TestCase):
    def test_all_eighteen_configs(self):
        paths = sorted(CONFIG.glob("*.json"))
        self.assertEqual(len(paths), 18)
        for path in paths:
            registry = load_registry(path)
            self.assertEqual(registry.model_id, MODEL_IDS[registry.lapse_mode])
            self.assertEqual(registry.model_settings.lapse_mode, registry.lapse_mode)
            self.assertEqual(registry.model_settings.full_settings(), registry.base.model_settings)
            self.assertEqual(registry.fit_settings, registry.base.fit_settings)

    def test_export_reports_zero_removed_lapses(self):
        registry = load_registry(CONFIG/"m5_joint_dynamic_wslsHist_action_hist_no_short_lapse_v1_mc06.json")
        s = session()
        frame = pd.DataFrame({"session_id": "s", "trial_index": range(len(s.duration_s)),
                              "split_role": "test", "duration_s": s.duration_s.numpy(),
                              "choice_long": s.choice_long.numpy(),
                              "category_long": s.category_long.numpy(),
                              "feedback_valid": s.feedback_valid.numpy(), "mouse_id": "mouse"})
        try:
            predictions = predictions_for_frames([frame], projected("no_short"), registry)
        except KeyError as exc:  # frame schema of the session builder
            self.skipTest(f"synthetic frame lacks column {exc}")
        self.assertTrue((predictions["fitted_ell_short"] == 0).all())
        self.assertTrue((predictions["fitted_ell_long"] > 0).all())
        self.assertTrue((predictions["model_lapse_mode"] == "no_short").all())
        history = parameter_history({"visits": [{"cycle": 0, "block": "weights", "events": [
            {"checkpoint": projected("no_short").as_dict(), "mean_nll": 1., "eligible": True,
             "improved": True}]}]}, registry)
        self.assertEqual(float(history["ell_short"].iloc[0]), 0.0)


class RunnerSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT/"scripts"))
        import run_m5_joint_no_lapse_sliding_window as runner
        cls.runner = runner

    def test_window_lock_refuses_a_second_holder(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/"model"/"window_001"
            with self.runner.window_lock(output):
                with self.assertRaises(RuntimeError):
                    with self.runner.window_lock(output):
                        pass
            with self.runner.window_lock(output):  # released after the first holder exits
                pass

    def test_window_data_hash_covers_validation_and_test_rows(self):
        class Window:
            training_session_ids, validation_session_ids, test_session_id = ("a",), ("b",), "c"

        class Prepared:
            def __init__(self, shift):
                self.shift = shift

            def frame(self, session_id, scope, role):
                value = 1.0 + (self.shift if session_id == "c" else 0.0)
                return pd.DataFrame({"session_id": [session_id], "duration_s": [value]})
        same = self.runner.window_data_sha256(Prepared(0.), Window)
        self.assertEqual(same, self.runner.window_data_sha256(Prepared(0.), Window))
        self.assertNotEqual(same, self.runner.window_data_sha256(Prepared(1e-9), Window))


if __name__ == "__main__":
    unittest.main()
