#!/usr/bin/env python3
"""Independent M5 rolling 9/3/1 fitting from each window's three pure saved winners.

No M5 parameters are carried between windows. No standalone model is refitted,
and no separate per-session fine-tuning is performed by this runner.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
import shutil
from pathlib import Path
import sys
import time

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from m0_sliding_window_v1.experiment import (
    build_sliding_windows, prediction_performance, prepare_full_session_matched_data,
)
from m0_sensory_v1.model.m1_session import m1_session_trials_from_frame
from m5_pure_joint_history_v1 import MODEL_ID
from m5_pure_joint_history_v1.analysis import (
    allocation_diagnostics, parameter_history, predictions_for_frames,
)
from m5_pure_joint_history_v1.fit import fit
from m5_pure_joint_history_v1.model import Objective
from m5_pure_joint_history_v1.parameters import Checkpoint, PARAMETER_ORDER
from m5_pure_joint_history_v1.registry import load_registry
from m5_pure_joint_history_v1.sources import (
    assemble_and_embed, file_sha256, load_window_sources, verify_embeddings,
)


# Mandatory outputs shared by publication, overwrite cleanup, and resume checks.
REQUIRED_ARTIFACTS = (
    "fit_result.json", "trial_predictions.csv", "split_and_session_metrics.csv",
    "parameter_history.csv", "history_allocation_diagnostics.json",
    "weight_transfer_nll.csv", "block_cut_audit.csv", "parameter_displacement.json",
    "reference_equivalence.json", "source_provenance.json", "initialization_provenance.json",
    "optimization_checkpoint.json",
)


def atomic_json(payload, path):
    """Strict JSON; interrupted writes cannot replace a valid checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def code_fingerprint():
    """Hash M5 and all imported model primitives through source-tree content."""
    digest = sha256()
    paths = sorted((ROOT / "src").rglob("*.py"))
    paths.append(Path(__file__).resolve())
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def window_fingerprint(prepared, window, registry, sources, settings):
    payload = {"code_sha256": code_fingerprint(), "registry_sha256": registry.config_sha256,
               "model_settings": asdict(registry.model_settings), "fit_settings": asdict(settings),
               "source_sha256": list(prepared.source_sha256), "window": window.as_dict(),
               "source_fits": {name: source.provenance for name, source in sources.items()}}
    return {"sha256": sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(),
            "inputs": payload}


def run_window(prepared, window, registry, args, settings):
    """Validate sources before output mutation; save a complete journal per visit."""
    sources = load_window_sources(args.source_results_dir, prepared, window, registry)
    frames = [prepared.frame(s, "full", "train") for s in window.training_session_ids]
    sessions = tuple(m1_session_trials_from_frame(frame, split_role="train") for frame in frames)
    objective = Objective(sessions, registry.model_settings)
    initializations, references = assemble_and_embed(sources)
    fingerprint = window_fingerprint(prepared, window, registry, sources, settings)
    output = args.output_dir / MODEL_ID / prepared.mouse_id / "full_session_matched_v1" / window.directory_name
    result_path, manifest_path = output / "fit_result.json", output / "window_manifest.json"
    if output.exists() and not args.overwrite:
        if args.resume and result_path.is_file() and manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())
            if manifest.get("status") == "complete" and manifest.get("fingerprint") == fingerprint:
                artifacts = manifest.get("artifact_sha256", {})
                saved_visits = {name for name in artifacts if name.startswith("visits/")}
                actual_visits = {p.relative_to(output).as_posix()
                                 for p in (output/"visits").rglob("*") if p.is_file()}
                if (set(REQUIRED_ARTIFACTS).issubset(artifacts) and saved_visits and saved_visits == actual_visits
                        and "optimization_checkpoint.json" in artifacts
                        and all((output/name).is_file() and file_sha256(output/name) == checksum
                                for name, checksum in artifacts.items())):
                    print(f"window={window.window_id:03d} status=resumed_complete", flush=True)
                    return manifest
        raise RuntimeError(f"Existing M5 output is incomplete/stale or resume was not requested: {output}. "
                           "Inspect it and use --overwrite only to replace this M5 window.")
    audit = verify_embeddings(objective, references, sources, tolerance=registry.source_match_tolerance)
    output.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        # Remove only this M5 window's old journal, after source validation.
        visits = output/"visits"
        if visits.is_symlink():
            visits.unlink()
        elif visits.exists():
            shutil.rmtree(visits)
        for name in (*REQUIRED_ARTIFACTS, "window_manifest.json"):
            (output/name).unlink(missing_ok=True)
    started = time.monotonic()
    atomic_json({name: source.provenance for name, source in sources.items()}, output/"source_provenance.json")
    atomic_json(audit, output/"reference_equivalence.json")
    atomic_json({"lapse_candidates": {name: p.as_dict() for name, p in initializations.items()},
                 "parameter_order": list(PARAMETER_ORDER)},
                output/"initialization_provenance.json")
    atomic_json({"status": "running", "fingerprint": fingerprint, **window.as_dict()}, manifest_path)
    def progress(record):
        atomic_json(record, output/"optimization_checkpoint.json")
        visit = record["latest_visit"]
        atomic_json(visit, output/"visits"/f"visit_{progress.count:04d}_{visit['block']}.json")
        progress.count += 1
        score = (f"{visit['fresh_mean_nll']:.10f}" if visit["fresh_mean_nll"] is not None
                 else "verification_failed")
        print(f"window={window.window_id:03d} cycle={visit['cycle']:02d} block={visit['block']} "
              f"working_nll={score} best_nll={record['overall_mean_nll']:.10f}",
              flush=True)
    progress.count = 0
    try:
        result = fit(objective, initializations, references, settings, progress=progress)
        result.update({"model_id": MODEL_ID, "mouse_id": prepared.mouse_id,
                       "window": window.as_dict(), "reference_equivalence": audit,
                       "source_provenance": {name: source.provenance for name, source in sources.items()}})
        atomic_json(result, result_path)
        if result["failures"]:
            raise RuntimeError("Pure M5 optimization evaluation failed; inspect fit_result.json and visits")
        best = Checkpoint.from_dict(result["best_checkpoint"])
        initial = Checkpoint.from_dict(result["initial_checkpoint"])
        atomic_json({"lapse_candidates": {name: p.as_dict() for name, p in initializations.items()},
                     "selected_lapse_source": result["initial_lapse_source"],
                     "selected_checkpoint": initial.as_dict(),
                     "parameter_order": list(PARAMETER_ORDER)}, output/"initialization_provenance.json")
        # Validation/test frames are only evaluated after final training-NLL
        # selection. Every session resets independently, including test.
        frames.extend(prepared.frame(s, "full", "validation") for s in window.validation_session_ids)
        frames.append(prepared.frame(window.test_session_id, "full", "test"))
        predictions = predictions_for_frames(frames, best, registry)
        predictions.to_csv(output/"trial_predictions.csv", index=False)
        prediction_performance(predictions).to_csv(output/"split_and_session_metrics.csv", index=False)
        parameter_history(result, registry).to_csv(output/"parameter_history.csv", index=False)
        diagnostics, transfers = allocation_diagnostics(objective, best)
        atomic_json(diagnostics, output/"history_allocation_diagnostics.json")
        transfers.to_csv(output/"weight_transfer_nll.csv", index=False)
        relevant = {*window.training_session_ids, *window.validation_session_ids, window.test_session_id}
        block_audit = prepared.full_session_block_audit()
        block_audit.loc[block_audit["session_id"].isin(relevant)].to_csv(output/"block_cut_audit.csv", index=False)
        initial_parameters = objective.parameters(initial.raw_tensor()).as_tensor()
        final_parameters = objective.parameters(best.raw_tensor()).as_tensor()
        initial_weights = {"action": initial.weights[0], "wsls": initial.weights[1],
                           "dynamic": 1-sum(initial.weights)}
        final_weights = {"action": best.weights[0], "wsls": best.weights[1],
                         "dynamic": 1-sum(best.weights)}
        weight_displacement = {name: final_weights[name]-initial_weights[name]
                               for name in initial_weights}
        atomic_json({"initial_scientific_parameters": initial_parameters.tolist(),
                     "final_scientific_parameters": final_parameters.tolist(),
                     "scientific_parameter_displacement": (final_parameters-initial_parameters).tolist(),
                     "scientific_parameter_order": list(PARAMETER_ORDER[:-2]),
                     "initial_weights": initial_weights,
                     "final_weights": final_weights,
                     "weight_displacement": weight_displacement,
                     "independent_weight_order": ["action", "wsls"],
                     "derived_weight": "dynamic",
                     "penalty_or_proximity_constraint": "none"}, output/"parameter_displacement.json")
        artifact_names = (*REQUIRED_ARTIFACTS,
                          *(p.relative_to(output).as_posix()
                            for p in sorted((output/"visits").rglob("*")) if p.is_file()))
        manifest = {"model_id": MODEL_ID, "mouse_id": prepared.mouse_id,
                    "workflow": "full_session_matched", "status": "complete", **window.as_dict(),
                    "fingerprint": fingerprint, "converged": result["converged"],
                    "working_run_converged": result["working_run_converged"],
                    "selected_checkpoint_stationary": result["selected_checkpoint_stationary"],
                    "termination_reason": result["termination_reason"],
                    "selected_source": result["selected_source"], "best_checkpoint": best.as_dict(),
                    "best_training_mean_nll": result["recalculated_best_training_mean_nll"],
                    "best_reference_training_mean_nll": result["best_reference_training_mean_nll"],
                    "reference_guarantee_passed": result["reference_guarantee_passed"],
                    "tail_policy": settings.tail_policy,
                    "training_mean_tail_probability": result["training_mean_tail_probability"],
                    "tail_occupancy_exceeds_source_threshold": result["tail_occupancy_exceeds_source_threshold"],
                    "source_fit_warnings": {name: source.provenance["warning"] for name, source in sources.items()
                                            if source.provenance["warning"] is not None},
                    "rolling_test_scope": "full_session", "single_session_fine_tuning": False,
                    "elapsed_seconds": time.monotonic()-started,
                    "artifact_sha256": {name: file_sha256(output/name) for name in artifact_names}}
        atomic_json(manifest, manifest_path)
        return manifest
    except Exception as exc:
        atomic_json({"status": "failed", "fingerprint": fingerprint, **window.as_dict(),
                     "exception_type": type(exc).__name__, "exception_message": str(exc),
                     "elapsed_seconds": time.monotonic()-started}, manifest_path)
        raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-data-root", required=True, type=Path)
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--source-results-dir", type=Path, default=ROOT/"results_sliding_window")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"results_sliding_window")
    parser.add_argument("--window-id", type=int, action="append", help="Run only these existing window IDs")
    parser.add_argument("--window-limit", type=int, help="Explicit development limit")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="Replace selected M5 windows only")
    for name in ("maximum-cycles", "weight-steps", "lapse-steps", "action-steps", "wsls-steps", "dynamic-steps"):
        parser.add_argument("--"+name, type=int, default=None, help="Explicit recorded fitting-budget override")
    args = parser.parse_args(argv)
    for name in ("window_limit", "maximum_cycles", "weight_steps", "lapse_steps",
                 "action_steps", "wsls_steps", "dynamic_steps"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_','-')} must be positive")
    if not 1 <= args.threads <= 32:
        parser.error("--threads must be between 1 and 32")
    if args.window_id and any(value <= 0 for value in args.window_id):
        parser.error("--window-id must be positive")
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite are mutually exclusive")
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    registry = load_registry(args.registry)
    overrides = {name: getattr(args, name) for name in ("maximum_cycles", "weight_steps",
                 "lapse_steps", "action_steps", "wsls_steps", "dynamic_steps") if getattr(args, name) is not None}
    settings = replace(registry.fit_settings, **overrides)
    prepared = prepare_full_session_matched_data(args.raw_data_root, registry.data_registry)
    windows = build_sliding_windows(prepared.assignments)
    if args.window_id:
        unknown = set(args.window_id)-{w.window_id for w in windows}
        if unknown:
            raise ValueError(f"Unknown window IDs: {sorted(unknown)}")
        windows = tuple(w for w in windows if w.window_id in args.window_id)
    if args.window_limit:
        windows = windows[:args.window_limit]
    manifests = []
    for window in windows:
        print(f"window={window.window_id:03d} status=validating_three_pure_source_fits", flush=True)
        manifests.append(run_window(prepared, window, registry, args, settings))
    # The run manifest is additive and identifies its selected window subset;
    # it never claims that unexecuted windows were fitted.
    root = args.output_dir/MODEL_ID/prepared.mouse_id/"full_session_matched_v1"
    window_ids = [w.window_id for w in windows]
    selection_hash = sha256(json.dumps(window_ids).encode()).hexdigest()[:12]
    # Long subject histories must not exceed filesystem filename limits.
    tag = f"{window_ids[0]:03d}-{window_ids[-1]:03d}_{selection_hash}"
    atomic_json({"model_id": MODEL_ID, "mouse_id": prepared.mouse_id,
                 "workflow": "full_session_matched", "window_ids": [w.window_id for w in windows],
                 "parameter_order": list(PARAMETER_ORDER), "fit_settings": asdict(settings),
                 "overrides": overrides, "window_statuses": [{"window_id": m["window_id"],
                 "converged": m["converged"], "selected_source": m["selected_source"]} for m in manifests],
                 "cross_window_parameter_carryover": False, "single_session_fine_tuning": False},
                root/f"run_manifest_windows_{tag}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
