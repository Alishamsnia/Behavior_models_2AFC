#!/usr/bin/env python3
"""Lapse-removed full-M5 rolling 9/3/1 fits (no_lapse / no_short_lapse / no_long_lapse).

The variant comes from the registry (isolated_models/config/m5_joint_no_lapse_v1/).
Each window starts from that window's four saved donor winners (the same
start as the full model), with the removed lapse(s) dropped. There are no
protected references: the saved result is the best eligible checkpoint of
the joint run. No parameters are carried between windows; no donor is refit.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, replace
from hashlib import sha256
import fcntl
import json
import shutil
from pathlib import Path
import sys
import time

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for _directory in (ROOT / "isolated_models", ROOT / "src"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

from m0_sliding_window_v1.experiment import (  # noqa: E402
    build_sliding_windows, prediction_performance, prepare_full_session_matched_data,
)
from m0_sensory_v1.model.m1_session import m1_session_trials_from_frame  # noqa: E402
from m5_joint_history_v1.parameters import PARAMETER_ORDER, Checkpoint  # noqa: E402
from m5_joint_history_v1.sources import file_sha256, load_window_sources  # noqa: E402
from m5_joint_no_lapse_v1.analysis import (  # noqa: E402
    allocation_diagnostics, clamp_diagnostics, parameter_history, predictions_for_frames,
)
from m5_joint_no_lapse_v1.fit import fit  # noqa: E402
from m5_joint_no_lapse_v1.model import Objective  # noqa: E402
from m5_joint_no_lapse_v1.parameters import (  # noqa: E402
    REMOVED_RAW_SENTINEL, free_parameter_order, removed_lapses, validate_raw,
)
from m5_joint_no_lapse_v1.registry import load_registry  # noqa: E402
from m5_joint_no_lapse_v1.sources import audit_initialization  # noqa: E402

CORE_ARTIFACTS = (
    "fit_result.json", "trial_predictions.csv", "split_and_session_metrics.csv",
    "parameter_history.csv", "history_allocation_diagnostics.json", "weight_transfer_nll.csv",
    "block_cut_audit.csv", "parameter_displacement.json", "donor_replay_audit.json",
    "lapse_removal_audit.json", "probability_clamp_diagnostics.json",
    "source_provenance.json", "initialization_provenance.json",
)


def atomic_json(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def code_fingerprint():
    """All of src (imported primitives), this package, and this runner."""
    digest = sha256()
    paths = sorted((ROOT / "src").rglob("*.py"))
    paths += sorted((ROOT / "isolated_models" / "m5_joint_no_lapse_v1").rglob("*.py"))
    paths.append(Path(__file__).resolve())
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def window_data_sha256(prepared, window):
    """Content of every prepared session row the window uses (train, validation, test).

    Covers data adapters (MC16/MC17 layout, YH24LG names) without hashing
    adapter files that unrelated models also edit.
    """
    digest = sha256()
    roles = ([(s, "train") for s in window.training_session_ids]
             + [(s, "validation") for s in window.validation_session_ids]
             + [(window.test_session_id, "test")])
    for session_id, role in roles:
        frame = prepared.frame(session_id, "full", role)
        digest.update(f"{session_id}|{role}|{list(frame.columns)}".encode())
        digest.update(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    return digest.hexdigest()


@contextmanager
def window_lock(output):
    """Exclusive per-window lock for every entry point (queue, dispatcher, direct runner)."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output.parent/f".{output.name}.lock", "w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Window is being fitted by another process: {output}") from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def window_fingerprint(prepared, window, registry, sources, settings):
    payload = {"code_sha256": code_fingerprint(), "registry_sha256": registry.config_sha256,
               "window_data_sha256": window_data_sha256(prepared, window),
               "model_settings": asdict(registry.model_settings), "fit_settings": asdict(settings),
               "source_sha256": list(prepared.source_sha256), "window": window.as_dict(),
               "source_fits": {name: source.provenance for name, source in sources.items()}}
    return {"sha256": sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(),
            "inputs": payload}


def identity(registry):
    order = free_parameter_order(registry.lapse_mode)
    return {"lapse_mode": registry.lapse_mode,
            "removed_lapses": list(removed_lapses(registry.lapse_mode)),
            "fixed_parameters": {name: 0.0 for name in removed_lapses(registry.lapse_mode)},
            "removed_raw_sentinel": REMOVED_RAW_SENTINEL,
            "free_parameter_order": list(order), "number_of_free_parameters": len(order)}


def resume_matches(output, manifest, registry, fingerprint):
    if manifest.get("status") != "complete" or manifest.get("fingerprint") != fingerprint:
        return False
    artifacts = manifest.get("artifact_sha256", {})
    if not set(CORE_ARTIFACTS).issubset(artifacts) or "optimization_checkpoint.json" not in artifacts:
        return False
    saved_visits = {name for name in artifacts if name.startswith("visits/")}
    actual_visits = {p.relative_to(output).as_posix() for p in (output/"visits").rglob("*") if p.is_file()}
    if not saved_visits or saved_visits != actual_visits:
        return False
    if not all((output/name).is_file() and file_sha256(output/name) == checksum
               for name, checksum in artifacts.items()):
        return False
    try:
        result = json.loads((output/"fit_result.json").read_text())
        expected = identity(registry)
        for record in (manifest, result):
            if record.get("model_id") != registry.model_id:
                return False
            if any(record.get(key) != value for key, value in expected.items()):
                return False
        if manifest["best_checkpoint"] != result["best_checkpoint"]:
            return False
        best = Checkpoint.from_dict(result["best_checkpoint"])
        if best.kappa_mode != "free" or best.mode != "joint":
            return False
        validate_raw(best.raw_tensor(), registry.lapse_mode)
    except (ValueError, KeyError, TypeError, OSError, FloatingPointError):
        return False
    return True


def output_directory(args, registry, prepared, window):
    return (args.output_dir / registry.model_id / prepared.mouse_id /
            "full_session_matched_v1" / window.directory_name)


def run_window(prepared, window, registry, args, settings):
    with window_lock(output_directory(args, registry, prepared, window)):
        return _run_window(prepared, window, registry, args, settings)


def _run_window(prepared, window, registry, args, settings):
    """Validate donors before output mutation; save a complete journal per visit."""
    sources = load_window_sources(args.source_results_dir, prepared, window, registry)
    frames = [prepared.frame(s, "full", "train") for s in window.training_session_ids]
    sessions = tuple(m1_session_trials_from_frame(frame, split_role="train") for frame in frames)
    objective = Objective(sessions, registry.sensory.task_moments, registry.model_settings)
    fingerprint = window_fingerprint(prepared, window, registry, sources, settings)
    output = output_directory(args, registry, prepared, window)
    result_path, manifest_path = output / "fit_result.json", output / "window_manifest.json"
    if output.exists() and not args.overwrite:
        if args.resume and result_path.is_file() and manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())
            if resume_matches(output, manifest, registry, fingerprint):
                print(f"window={window.window_id:03d} status=resumed_complete", flush=True)
                return manifest
        raise RuntimeError(f"Existing output is incomplete/stale or resume was not requested: {output}. "
                           "Inspect it and use --overwrite only to replace this window.")
    initial, donor_audit, lapse_audit = audit_initialization(
        objective, sources, tolerance=registry.source_match_tolerance)
    output.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        visits = output/"visits"
        if visits.is_symlink():
            visits.unlink()
        elif visits.exists():
            shutil.rmtree(visits)
        (output/"optimization_checkpoint.json").unlink(missing_ok=True)
    started = time.monotonic()
    atomic_json({name: source.provenance for name, source in sources.items()}, output/"source_provenance.json")
    atomic_json({"scope": "saved_donors_replayed_under_parent_full_m5_with_lapse",
                 "references": donor_audit}, output/"donor_replay_audit.json")
    atomic_json(lapse_audit, output/"lapse_removal_audit.json")
    atomic_json({"checkpoint": initial.as_dict(), "parameter_order": list(PARAMETER_ORDER),
                 **identity(registry)}, output/"initialization_provenance.json")
    atomic_json({"status": "running", "fingerprint": fingerprint, **window.as_dict()}, manifest_path)

    def progress(record):
        atomic_json(record, output/"optimization_checkpoint.json")
        visit = record["latest_visit"]
        atomic_json(visit, output/"visits"/f"visit_{progress.count:04d}_{visit['block']}.json")
        progress.count += 1
        print(f"window={window.window_id:03d} cycle={visit['cycle']:02d} block={visit['block']} "
              f"working_nll={visit['fresh_mean_nll']:.10f} best_nll={record['overall_mean_nll']:.10f}",
              flush=True)
    progress.count = 0
    try:
        result = fit(objective, initial, settings, progress=progress)
        result.update({"model_id": registry.model_id, "mouse_id": prepared.mouse_id,
                       "window": window.as_dict(), **identity(registry),
                       "donor_replay_audit": donor_audit, "lapse_removal_audit": lapse_audit,
                       "source_provenance": {name: source.provenance for name, source in sources.items()}})
        atomic_json(result, result_path)
        best = Checkpoint.from_dict(result["best_checkpoint"])
        frames.extend(prepared.frame(s, "full", "validation") for s in window.validation_session_ids)
        frames.append(prepared.frame(window.test_session_id, "full", "test"))
        predictions = predictions_for_frames(frames, best, registry)
        predictions.to_csv(output/"trial_predictions.csv", index=False)
        prediction_performance(predictions).to_csv(output/"split_and_session_metrics.csv", index=False)
        atomic_json(clamp_diagnostics(predictions, registry), output/"probability_clamp_diagnostics.json")
        parameter_history(result, registry).to_csv(output/"parameter_history.csv", index=False)
        diagnostics, transfers = allocation_diagnostics(objective, best)
        atomic_json(diagnostics, output/"history_allocation_diagnostics.json")
        transfers.to_csv(output/"weight_transfer_nll.csv", index=False)
        relevant = {*window.training_session_ids, *window.validation_session_ids, window.test_session_id}
        block_audit = prepared.full_session_block_audit()
        block_audit.loc[block_audit["session_id"].isin(relevant)].to_csv(output/"block_cut_audit.csv", index=False)
        initial_parameters = objective.parameters(initial.raw_tensor()).as_tensor()
        final_parameters = objective.parameters(best.raw_tensor()).as_tensor()
        atomic_json({"initial_scientific_parameters": initial_parameters.tolist(),
                     "final_scientific_parameters": final_parameters.tolist(),
                     "scientific_parameter_displacement": (final_parameters-initial_parameters).tolist(),
                     "penalty_or_proximity_constraint": "none"}, output/"parameter_displacement.json")
        artifact_names = (*CORE_ARTIFACTS, "optimization_checkpoint.json",
                          *(p.relative_to(output).as_posix()
                            for p in sorted((output/"visits").rglob("*")) if p.is_file()))
        manifest = {"model_id": registry.model_id, "mouse_id": prepared.mouse_id,
                    "workflow": "full_session_matched", "status": "complete", **window.as_dict(),
                    **identity(registry),
                    "fingerprint": fingerprint, "converged": result["converged"],
                    "working_run_converged": result["working_run_converged"],
                    "selected_checkpoint_stationary": result["selected_checkpoint_stationary"],
                    "termination_reason": result["termination_reason"],
                    "selected_source": result["selected_source"], "best_checkpoint": best.as_dict(),
                    "best_training_mean_nll": result["recalculated_best_training_mean_nll"],
                    "protected_references": False,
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
    parser.add_argument("--overwrite", action="store_true", help="Replace selected windows only")
    for name in ("maximum-cycles", "weight-steps", "sensory-steps", "action-steps", "wsls-steps", "dynamic-steps"):
        parser.add_argument("--"+name, type=int, default=None, help="Explicit recorded fitting-budget override")
    args = parser.parse_args(argv)
    for name in ("window_limit", "maximum_cycles", "weight_steps", "sensory_steps",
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
                 "sensory_steps", "action_steps", "wsls_steps", "dynamic_steps") if getattr(args, name) is not None}
    settings = replace(registry.fit_settings, **overrides)
    prepared = prepare_full_session_matched_data(args.raw_data_root, registry.sensory)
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
        print(f"window={window.window_id:03d} status=validating_four_source_fits", flush=True)
        manifests.append(run_window(prepared, window, registry, args, settings))
    root = args.output_dir/registry.model_id/prepared.mouse_id/"full_session_matched_v1"
    window_ids = [w.window_id for w in windows]
    selection_hash = sha256(json.dumps(window_ids).encode()).hexdigest()[:12]
    tag = f"{window_ids[0]:03d}-{window_ids[-1]:03d}_{selection_hash}"
    atomic_json({"model_id": registry.model_id, "mouse_id": prepared.mouse_id,
                 "workflow": "full_session_matched", "window_ids": window_ids,
                 "parameter_order": list(PARAMETER_ORDER), "fit_settings": asdict(settings),
                 **identity(registry), "overrides": overrides,
                 "window_statuses": [{"window_id": m["window_id"], "converged": m["converged"],
                                      "selected_source": m["selected_source"]} for m in manifests],
                 "cross_window_parameter_carryover": False, "single_session_fine_tuning": False},
                root/f"run_manifest_windows_{tag}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
