"""End-to-end M5 source validation, isolated output and resume checks."""

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from io import StringIO
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from m0_sliding_window_v1.experiment import PreparedSlidingData, build_sliding_windows
from m0_sensory_v1.model.m1_session import m1_session_trials_from_frame
from m5_pure_joint_history_v1.analysis import predictions_for_frames
from m5_pure_joint_history_v1.model import Objective
from m5_pure_joint_history_v1.parameters import Checkpoint, encode
from test_m5_pure_joint_history import source_evaluation
from m5_pure_joint_history_v1.registry import SOURCE_IDS, load_registry
from m5_pure_joint_history_v1.sources import (
    assemble_and_embed, file_sha256, load_window_sources, verify_embeddings,
)

torch.set_num_threads(1)


def fixture(registry, source_root):
    assignments = pd.DataFrame({"session_id": [f"session{i}" for i in range(1, 14)],
                                "chronological_rank": range(1, 14), "mouse_id": "MC08"})
    frames = []
    for row in assignments.itertuples(index=False):
        frames.append(pd.DataFrame({"mouse_id": "MC08", "session_id": row.session_id,
            "chronological_rank": row.chronological_rank, "trial_index": range(1, 7),
            "duration_s": [.4, float("nan"), .7, 2.1, .6, 1.9], "choice_long": [0., 1., 1., 1., 0., 1.],
            "category_long": [0., 1., float("nan"), 1., 0., 1.], "feedback_valid": [True, True, False, True, True, True],
            "source_sha256": "synthetic_fixture_checksum", "experiment_partition": "full_session",
            "block_index": [1, 1, 2, 2, 3, 3]}))
    canonical = pd.concat(frames, ignore_index=True)
    audit = canonical[["session_id", "chronological_rank", "block_index"]].drop_duplicates()
    prepared = PreparedSlidingData("MC08", assignments, canonical, {}, audit,
                                   ("synthetic_fixture",), ("synthetic_fixture_checksum",))
    window = build_sliding_windows(assignments)[0]
    training = [prepared.frame(s, "full", "train") for s in window.training_session_ids]
    objective = Objective([m1_session_trials_from_frame(f, split_role="train") for f in training],
                          registry.model_settings)
    scientific = torch.tensor([.08, .12, -.7, -1.1, -3., 1.2, .07], dtype=torch.float64)
    raw = encode(scientific)
    for name, model_id in SOURCE_IDS.items():
        directory = source_root/model_id/"MC08/full_session_matched_v1"/window.directory_name
        directory.mkdir(parents=True)
        indices = {"action": [0, 1, 2], "wsls": [0, 1, 3], "dynamic": [0, 1, 4, 5, 6]}[name]
        own_raw, own_scientific = raw[indices].clone(), scientific[indices].clone()
        lapse = {"action": [.08, .12], "wsls": [.2, .3], "dynamic": [.15, .25]}[name]
        own_scientific[:2] = torch.tensor(lapse, dtype=torch.float64)
        own_raw[:2] = torch.logit(own_scientific[:2])
        outputs, total_nll, count = [], 0., 0
        for frame in training:
            frame = frame.copy()
            session = m1_session_trials_from_frame(frame, split_role="train")
            result = source_evaluation(name, session, own_raw, registry.model_settings)
            frame["model_probability_long"] = result.predictions.probability_long.numpy()
            frame["model_evaluated"] = result.predictions.valid_choice_mask.numpy()
            frame["per_trial_negative_log_likelihood"] = result.per_trial_negative_log_likelihood.numpy()
            outputs.append(frame)
            total_nll += float(result.negative_log_likelihood)
            count += result.valid_trial_count
        pd.concat(outputs, ignore_index=True).to_csv(directory/"trial_predictions.csv", index=False)
        loss = total_nll/count
        run = {"start_id": 1, "best_raw_parameters": own_raw.tolist(),
               "best_constrained_parameters": own_scientific.tolist(),
               "recalculated_best_training_mean_nll": float(loss),
               "registry_config_sha256": file_sha256(registry.sources[name].config_path),
               "converged": name != "wsls", "exception_message": None}
        summary = {"model_id": model_id, "mouse_id": "MC08", "winner_start_id": 1, "runs": [run]}
        manifest = {"status": "complete", "workflow": "full_session_matched", "model_id": model_id,
                    "mouse_id": "MC08", "rolling_test_scope": "full_session", **window.as_dict(),
                    "winner_best_constrained_parameters": own_scientific.tolist()}
        (directory/"fit_result.json").write_text(json.dumps(summary))
        (directory/"window_manifest.json").write_text(json.dumps(manifest))
    return prepared, window, objective


class SourceAndRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.registry = load_registry(ROOT/"config/m5_pure_joint_dynamic_wslsHist_action_hist_v1.json")
        self.prepared, self.window, self.objective = fixture(self.registry, self.root/"sources")

    def tearDown(self):
        self.temp.cleanup()

    def source_directory(self, name):
        return self.root/"sources"/SOURCE_IDS[name]/"MC08/full_session_matched_v1"/self.window.directory_name

    def test_matching_sources_and_unconverged_flag(self):
        sources = load_window_sources(self.root/"sources", self.prepared, self.window, self.registry)
        self.assertEqual(sources["wsls"].provenance["warning"], "finite_unconverged_source_used")
        initial, references = assemble_and_embed(sources)
        self.assertEqual(tuple(initial), ("action", "wsls", "dynamic"))
        for name, point in initial.items():
            self.assertEqual(point.raw[:2], sources[name].raw[:2])
            self.assertEqual(point.raw[2], sources["action"].raw[2])
            self.assertEqual(point.raw[3], sources["wsls"].raw[2])
            self.assertEqual(point.raw[4:], sources["dynamic"].raw[2:])
        self.assertEqual(set(verify_embeddings(self.objective, references, sources)), set(SOURCE_IDS))

    def test_nullable_canonical_dtypes_match_csv_identifiers(self):
        canonical = self.prepared.canonical_trials.copy()
        canonical["trial_index"] = canonical["trial_index"].astype("Int64")
        canonical["session_id"] = canonical["session_id"].astype("string")
        canonical["source_sha256"] = canonical["source_sha256"].astype("string")
        prepared = replace(self.prepared, canonical_trials=canonical)
        sources = load_window_sources(self.root/"sources", prepared, self.window, self.registry)
        self.assertEqual(set(sources), set(SOURCE_IDS))

    def test_mismatched_source_rows_and_scope_are_rejected(self):
        directory = self.source_directory("action")
        path = directory/"window_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["training_session_ids"] = ["wrong_session"]
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "training_session_ids"):
            load_window_sources(self.root/"sources", self.prepared, self.window, self.registry)

    def test_changed_raw_data_and_source_exceptions_are_rejected(self):
        path = self.source_directory("action")/"trial_predictions.csv"
        data = pd.read_csv(path)
        data.loc[0, "duration_s"] += .2
        data.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "duration_s"):
            load_window_sources(self.root/"sources", self.prepared, self.window, self.registry)

    def test_source_prediction_mismatch_is_rejected(self):
        sources = load_window_sources(self.root/"sources", self.prepared, self.window, self.registry)
        sources["action"].predictions.loc[0, "model_probability_long"] += .01
        _, references = assemble_and_embed(sources)
        with self.assertRaisesRegex(ValueError, "boundary predictions"):
            verify_embeddings(self.objective, references, sources)

    def test_source_mask_mismatch_and_reject_unconverged_policy(self):
        sources = load_window_sources(self.root/"sources", self.prepared, self.window, self.registry)
        sources["action"].predictions.loc[0, "model_evaluated"] = False
        _, references = assemble_and_embed(sources)
        with self.assertRaisesRegex(ValueError, "likelihood mask"):
            verify_embeddings(self.objective, references, sources)
        with self.assertRaisesRegex(ValueError, "unconverged"):
            load_window_sources(self.root/"sources", self.prepared, self.window,
                                replace(self.registry, unconverged_source_policy="reject"))

    def test_source_raw_scientific_disagreement_and_missing_winner(self):
        path = self.source_directory("action")/"fit_result.json"
        original = json.loads(path.read_text())
        data = json.loads(path.read_text())
        data["runs"][0]["best_constrained_parameters"][2] += .1
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "raw/scientific"):
            load_window_sources(self.root/"sources", self.prepared, self.window, self.registry)
        original["winner_start_id"] = None
        path.write_text(json.dumps(original))
        with self.assertRaisesRegex(ValueError, "unique saved winner"):
            load_window_sources(self.root/"sources", self.prepared, self.window, self.registry)

    def test_failed_initialization_is_saved_as_failed_and_cannot_resume(self):
        spec = importlib.util.spec_from_file_location("m5_pure_failed_window_runner",
            ROOT/"scripts/run_m5_pure_joint_dynamic_wslsHist_action_hist_sliding_window.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        args = SimpleNamespace(source_results_dir=self.root/"sources", output_dir=self.root/"outputs",
                               overwrite=False, resume=False)
        settings = replace(self.registry.fit_settings, maximum_cycles=1, grid_divisions=2)
        with patch("m5_pure_joint_history_v1.fit.optimize_weights", side_effect=RuntimeError("deliberate weight failure")):
            with self.assertRaisesRegex(RuntimeError, "optimization evaluation failed"):
                runner.run_window(self.prepared, self.window, self.registry, args, settings)
        output = args.output_dir/runner.MODEL_ID/"MC08/full_session_matched_v1"/self.window.directory_name
        self.assertEqual(json.loads((output/"window_manifest.json").read_text())["status"], "failed")
        result = json.loads((output/"fit_result.json").read_text())
        self.assertIn("deliberate weight failure", result["failures"][0]["exception_message"])
        self.assertTrue(result["reference_guarantee_passed"])
        self.assertFalse((output/"trial_predictions.csv").exists())
        args.resume = True
        with self.assertRaisesRegex(RuntimeError, "stale"):
            runner.run_window(self.prepared, self.window, self.registry, args, settings)

    def test_cli_exposes_lapse_budget_and_rejects_invalid_arguments(self):
        spec = importlib.util.spec_from_file_location("m5_pure_cli",
            ROOT/"scripts/run_m5_pure_joint_dynamic_wslsHist_action_hist_sliding_window.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        base = ["--raw-data-root", "/data", "--registry", "/registry"]
        self.assertEqual(runner.parse_args(base+["--lapse-steps", "12"]).lapse_steps, 12)
        for extra in [["--lapse-steps", "0"], ["--resume", "--overwrite"], ["--sensory-steps", "2"]]:
            with self.assertRaises(SystemExit):
                runner.parse_args(base+extra)

    def test_fresh_verification_failure_persists_attempted_visit_and_fit(self):
        from m5_pure_joint_history_v1.fit import optimize_weights
        spec = importlib.util.spec_from_file_location("m5_pure_failed_verification_runner",
            ROOT/"scripts/run_m5_pure_joint_dynamic_wslsHist_action_hist_sliding_window.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        args = SimpleNamespace(source_results_dir=self.root/"sources", output_dir=self.root/"outputs",
                               overwrite=False, resume=False)
        settings = replace(self.registry.fit_settings, maximum_cycles=1, grid_divisions=2, weight_steps=1)
        pending = False
        original = Objective.evaluate
        def evaluate(obj, *args, **kwargs):
            nonlocal pending
            if pending:
                pending = False
                raise RuntimeError("fresh verification failed")
            return original(obj, *args, **kwargs)
        def weights(*args, **kwargs):
            nonlocal pending
            result = optimize_weights(*args, **kwargs)
            pending = True
            return result
        with patch.object(Objective, "evaluate", new=evaluate), \
             patch("m5_pure_joint_history_v1.fit.optimize_weights", side_effect=weights):
            with self.assertRaisesRegex(RuntimeError, "optimization evaluation failed"):
                runner.run_window(self.prepared, self.window, self.registry, args, settings)
        output = args.output_dir/runner.MODEL_ID/"MC08/full_session_matched_v1"/self.window.directory_name
        result = json.loads((output/"fit_result.json").read_text())
        visit = json.loads(next((output/"visits").glob("*.json")).read_text())
        self.assertIsNone(visit["fresh_mean_nll"])
        self.assertIn("attempted_checkpoint", visit)
        self.assertTrue(visit["events"])
        self.assertEqual(result["visits"][0], visit)
        self.assertEqual(json.loads((output/"window_manifest.json").read_text())["status"], "failed")

    def test_source_exception_is_not_accepted_as_finite_unconverged(self):
        path = self.source_directory("action")/"fit_result.json"
        data = json.loads(path.read_text())
        data["runs"][0]["exception_message"] = "failed optimization"
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "optimization exception"):
            load_window_sources(self.root/"sources", self.prepared, self.window, self.registry)

    def test_empty_parameter_history_csv_retains_schema(self):
        from m5_pure_joint_history_v1.analysis import parameter_history
        result = {"visits": [{"block": "weights", "events": []}]}
        frame = parameter_history(result, self.registry)
        reloaded = pd.read_csv(StringIO(frame.to_csv(index=False)))
        self.assertTrue(reloaded.empty)
        self.assertIn("mean_nll", reloaded.columns)
        self.assertIn("weight_dynamic", reloaded.columns)
        self.assertIn("bh", reloaded.columns)
        self.assertNotIn("w", reloaded.columns)

    def test_complete_synthetic_window_outputs_and_resume(self):
        spec = importlib.util.spec_from_file_location("m5_pure_window_runner",
            ROOT/"scripts/run_m5_pure_joint_dynamic_wslsHist_action_hist_sliding_window.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        args = SimpleNamespace(source_results_dir=self.root/"sources", output_dir=self.root/"outputs",
                               overwrite=False, resume=False)
        settings = replace(self.registry.fit_settings, maximum_cycles=1, grid_divisions=2,
                           weight_steps=2, lapse_steps=1, action_steps=1, wsls_steps=1, dynamic_steps=1)
        before = {str(p): file_sha256(p) for p in (self.root/"sources").rglob("*") if p.is_file()}
        manifest = runner.run_window(self.prepared, self.window, self.registry, args, settings)
        self.assertEqual(manifest["status"], "complete")
        self.assertFalse(manifest["single_session_fine_tuning"])
        self.assertTrue(manifest["reference_guarantee_passed"])
        output = args.output_dir/runner.MODEL_ID/"MC08/full_session_matched_v1"/self.window.directory_name
        predictions = pd.read_csv(output/"trial_predictions.csv")
        self.assertEqual(len(predictions), len(self.prepared.canonical_trials))
        self.assertEqual(set(predictions["split_role"]), {"train", "validation", "test"})
        for _, group in predictions.groupby("session_id"):
            self.assertAlmostEqual(float(group.iloc[0]["model_prior_long"]), .5)
        self.assertEqual(before, {str(p): file_sha256(p) for p in (self.root/"sources").rglob("*") if p.is_file()})
        displacement = json.loads((output/"parameter_displacement.json").read_text())
        for name in ("action", "wsls", "dynamic"):
            self.assertAlmostEqual(displacement["weight_displacement"][name],
                displacement["final_weights"][name]-displacement["initial_weights"][name])
        self.assertEqual(displacement["derived_weight"], "dynamic")
        # Removing both a mandatory file and its hash must still fail resume.
        prediction_bytes = (output/"trial_predictions.csv").read_bytes()
        (output/"trial_predictions.csv").unlink()
        incomplete = dict(manifest)
        incomplete["artifact_sha256"] = dict(manifest["artifact_sha256"])
        del incomplete["artifact_sha256"]["trial_predictions.csv"]
        runner.atomic_json(incomplete, output/"window_manifest.json")
        args.resume = True
        with self.assertRaisesRegex(RuntimeError, "stale"):
            runner.run_window(self.prepared, self.window, self.registry, args, settings)
        (output/"trial_predictions.csv").write_bytes(prediction_bytes)
        runner.atomic_json(manifest, output/"window_manifest.json")
        journal = output/"visits"
        extra = journal/"visit_9999_dynamic.json"
        extra.write_text('{"old_run": true}')
        args.resume = True
        with self.assertRaisesRegex(RuntimeError, "stale"):
            runner.run_window(self.prepared, self.window, self.registry, args, settings)
        extra.unlink()
        visit_path = next(journal.glob("*.json"))
        original = visit_path.read_bytes()
        visit_path.write_text('{"modified": true}')
        with self.assertRaisesRegex(RuntimeError, "stale"):
            runner.run_window(self.prepared, self.window, self.registry, args, settings)
        visit_path.write_bytes(original)
        visit_path.unlink()
        with self.assertRaisesRegex(RuntimeError, "stale"):
            runner.run_window(self.prepared, self.window, self.registry, args, settings)
        visit_path.write_bytes(original)
        resumed = runner.run_window(self.prepared, self.window, self.registry, args, settings)
        self.assertEqual(resumed, manifest)
        # Simulate a previous longer run and ensure overwrite replaces its journal.
        extra.write_text('{"old_run": true}')
        args.resume, args.overwrite = False, True
        replaced = runner.run_window(self.prepared, self.window, self.registry, args, settings)
        self.assertFalse(extra.exists())
        self.assertEqual(len(list(journal.glob("*.json"))), len(
            json.loads((output/"fit_result.json").read_text())["visits"]))
        args.resume, args.overwrite = True, False
        self.assertEqual(runner.run_window(self.prepared, self.window, self.registry, args, settings), replaced)
        with self.assertRaisesRegex(RuntimeError, "stale"):
            runner.run_window(self.prepared, self.window, self.registry, args, replace(settings, lapse_steps=2))
        # A failed replacement must not leave successful-run predictions/metrics.
        args.resume, args.overwrite = False, True
        with patch("m5_pure_joint_history_v1.fit.optimize_weights",
                   side_effect=RuntimeError("overwrite test failure")):
            with self.assertRaisesRegex(RuntimeError, "optimization evaluation failed"):
                runner.run_window(self.prepared, self.window, self.registry, args, settings)
        self.assertEqual(json.loads((output/"window_manifest.json").read_text())["status"], "failed")
        for name in ("trial_predictions.csv", "split_and_session_metrics.csv",
                     "weight_transfer_nll.csv", "parameter_displacement.json"):
            self.assertFalse((output/name).exists(), name)


if __name__ == "__main__":
    unittest.main()
