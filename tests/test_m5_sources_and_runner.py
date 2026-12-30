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

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from m0_sliding_window_v1.experiment import PreparedSlidingData, build_sliding_windows
from m0_sensory_v1.model.m1_session import m1_session_trials_from_frame
from m5_joint_history_v1.analysis import predictions_for_frames
from m5_joint_history_v1.model import Objective
from m5_joint_history_v1.parameters import Checkpoint, encode
from m5_joint_history_v1.registry import SOURCE_IDS, load_registry
from m5_joint_history_v1.sources import (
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
            "duration_s": [.4, 1.8, .7, 2.1, .6, 1.9], "choice_long": [0., 1., 1., 1., 0., 1.],
            "category_long": [0., 1., 0., 1., 0., 1.], "feedback_valid": True,
            "source_sha256": "synthetic_fixture_checksum", "experiment_partition": "full_session",
            "block_index": [1, 1, 2, 2, 3, 3]}))
    canonical = pd.concat(frames, ignore_index=True)
    audit = canonical[["session_id", "chronological_rank", "block_index"]].drop_duplicates()
    prepared = PreparedSlidingData("MC08", assignments, canonical, {}, audit,
                                   ("synthetic_fixture",), ("synthetic_fixture_checksum",))
    window = build_sliding_windows(assignments)[0]
    training = [prepared.frame(s, "full", "train") for s in window.training_session_ids]
    objective = Objective([m1_session_trials_from_frame(f, split_role="train") for f in training],
                          registry.sensory.task_moments, registry.model_settings)
    scientific = torch.tensor([.04, .55, .08, .12, 1.1, -.7, -1.1, -3., 1.2, .07], dtype=torch.float64)
    raw = encode(scientific)
    checkpoints = {"action": Checkpoint(tuple(raw.tolist()), (1., 0.)),
                   "wsls": Checkpoint(tuple(raw.tolist()), (0., 1.)),
                   "dynamic": Checkpoint(tuple(raw.tolist()), (0., 0.)),
                   "sensory": Checkpoint(tuple(raw.tolist()), (.3, .3), "sensory_only")}
    for name, model_id in SOURCE_IDS.items():
        directory = source_root/model_id/"MC08/full_session_matched_v1"/window.directory_name
        directory.mkdir(parents=True)
        point = checkpoints[name]
        predictions = predictions_for_frames(training, point, registry)
        predictions.to_csv(directory/"trial_predictions.csv", index=False)
        loss, _ = objective.evaluate(raw, point.weight_tensor(), mode=point.mode)
        if name == "sensory":
            own_raw, own_scientific = raw[:5], scientific[:5]
        elif name in {"action", "wsls"}:
            index = 5 if name == "action" else 6
            own_raw = torch.cat((raw[:5], raw[index:index+1]))
            own_scientific = torch.cat((scientific[:5], scientific[index:index+1]))
        else:
            own_raw = torch.cat((raw[:5], raw[7:]))
            own_scientific = torch.cat((scientific[:5], scientific[7:]))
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
        self.registry = load_registry(ROOT/"config/m5_joint_dynamic_wslsHist_action_hist_v1.json")
        self.prepared, self.window, self.objective = fixture(self.registry, self.root/"sources")

    def tearDown(self):
        self.temp.cleanup()

    def source_directory(self, name):
        return self.root/"sources"/SOURCE_IDS[name]/"MC08/full_session_matched_v1"/self.window.directory_name

    def test_matching_sources_and_unconverged_flag(self):
        sources = load_window_sources(self.root/"sources", self.prepared, self.window, self.registry)
        self.assertEqual(sources["wsls"].provenance["warning"], "finite_unconverged_source_used")
        initial, references = assemble_and_embed(sources)
        self.assertEqual(initial.raw[:5], sources["sensory"].raw)
        self.assertEqual(initial.raw[5], sources["action"].raw[5])
        self.assertEqual(initial.raw[6], sources["wsls"].raw[5])
        self.assertEqual(initial.raw[7:], sources["dynamic"].raw[5:])
        self.assertEqual(set(verify_embeddings(self.objective, references, sources)), set(SOURCE_IDS))

    def test_sensory_fallback_exports_inactive_history_parameters(self):
        sources = load_window_sources(self.root/"sources", self.prepared, self.window, self.registry)
        _, references = assemble_and_embed(sources)
        frame = self.prepared.frame(self.window.training_session_ids[0], "full", "train")
        exported = predictions_for_frames([frame], references["sensory"], self.registry)
        self.assertFalse(exported["model_history_parameters_active"].any())
        for name in ("weight_action", "weight_wsls", "weight_dynamic", "alpha_action", "alpha_wsls", "ah", "delta0", "bh"):
            self.assertTrue(exported["fitted_"+name].isna().all())
        self.assertTrue(exported["fitted_w"].notna().all())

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
        path = self.source_directory("sensory")/"trial_predictions.csv"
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

    def test_source_exception_is_not_accepted_as_finite_unconverged(self):
        path = self.source_directory("sensory")/"fit_result.json"
        data = json.loads(path.read_text())
        data["runs"][0]["exception_message"] = "failed optimization"
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "optimization exception"):
            load_window_sources(self.root/"sources", self.prepared, self.window, self.registry)

    def test_empty_parameter_history_csv_retains_schema(self):
        from m5_joint_history_v1.analysis import parameter_history
        result = {"visits": [{"block": "weights", "events": []}]}
        frame = parameter_history(result, self.registry)
        reloaded = pd.read_csv(StringIO(frame.to_csv(index=False)))
        self.assertTrue(reloaded.empty)
        self.assertIn("mean_nll", reloaded.columns)
        self.assertIn("weight_dynamic", reloaded.columns)
        self.assertIn("bh", reloaded.columns)

    def test_complete_synthetic_window_outputs_and_resume(self):
        spec = importlib.util.spec_from_file_location("m5_window_runner",
            ROOT/"scripts/run_m5_joint_dynamic_wslsHist_action_hist_sliding_window.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        args = SimpleNamespace(source_results_dir=self.root/"sources", output_dir=self.root/"outputs",
                               overwrite=False, resume=False)
        settings = replace(self.registry.fit_settings, maximum_cycles=1, grid_divisions=2,
                           weight_steps=2, sensory_steps=1, action_steps=1, wsls_steps=1, dynamic_steps=1)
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
            runner.run_window(self.prepared, self.window, self.registry, args, replace(settings, sensory_steps=2))


if __name__ == "__main__":
    unittest.main()
