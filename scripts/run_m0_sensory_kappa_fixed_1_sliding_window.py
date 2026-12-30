#!/usr/bin/env python3
"""Fit M0_sensory_v1_kappa_fixed_1 with M0's own sliding-window runner.

Same windows, eight starts (kappa set to 1), optimizer, convergence checks,
winner rule, fine-tuning stage and figures as M0. Only three things are
swapped in memory, and only in processes started from this script:

* the registry loader (fixed-kappa overlay on the frozen M0 registry);
* the resume fingerprint (adds this extension's code hash);
* the objective hook (installed by importing ``m0_sensory_kappa_fixed_v1``).

The MC16/MC17 and YH24LG data adapters are imported here too. They are the
same adapters the M0 runs used and pass every other filename through to the
original parser, so MC06/MC07/MC08 data are prepared exactly as before.
Everything is installed at import, so spawned window/start/session workers
(which re-import this script) get the same setup.

Usage:
  python scripts/run_m0_sensory_kappa_fixed_1_sliding_window.py <M0 runner arguments>
  python scripts/run_m0_sensory_kappa_fixed_1_sliding_window.py check --registry CONFIG
  python scripts/run_m0_sensory_kappa_fixed_1_sliding_window.py verify [--sliding-output-dir D] [--single-output-dir D]
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
for _directory in (REPO / "model_extensions", REPO / "extra_tools", REPO / "scripts", REPO / "src"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import run_mc16_mc17  # noqa: E402,F401  (installs MC16/MC17 + YH24LG adapters; others fall through)
from m0_sensory_v1.data import preparation  # noqa: E402
import m0_sensory_kappa_fixed_v1 as kappa_fixed  # noqa: E402  (installs the objective hook)
from m0_sensory_kappa_fixed_v1 import resume  # noqa: E402
import run_m0_sliding_window as runner  # noqa: E402

runner.load_model_registry = kappa_fixed.load_m0_kappa_fixed_registry
runner.manifest_fingerprint_for_write = resume.manifest_fingerprint_for_write
runner.manifest_fingerprint_is_stale = resume.manifest_fingerprint_is_stale

WORKFLOW_DIRECTORY = "full_session_matched_v1"


def process_state() -> dict[str, bool]:
    """What this process has installed (used by the nested-spawn check)."""

    return {
        "objective_hook": kappa_fixed.objective_hook_installed(),
        "registry_loader": runner.load_model_registry is kappa_fixed.load_m0_kappa_fixed_registry,
        "resume_write": runner.manifest_fingerprint_for_write is resume.manifest_fingerprint_for_write,
        "resume_stale": runner.manifest_fingerprint_is_stale is resume.manifest_fingerprint_is_stale,
        "mc16_adapter": preparation.parse_behavior_file_path(
            "MC16_block_single_interval_discrimination_202606_20260101_120000.mat"
        ).mouse_id == "MC16",
        "yh24lg_adapter": preparation.parse_behavior_file_path(
            "YH24LG_block_single_interval_discrimination_V_1_20250101_120000.mat"
        ).mouse_id == "YH24LG",
        "mc08_original_parser": preparation.parse_behavior_file_path(
            "MC08_SChR2_block_single_interval_discrimination_V_1_20250807_161922.mat"
        ).mouse_id == "MC08",
    }


def _spawn_probe(depth: int) -> dict[str, bool]:
    """Check the same two spawn levels used by windows and optimizer starts."""

    if depth:
        with ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            return pool.submit(_spawn_probe, depth - 1).result()
    return process_state()


def check(registry_path: Path) -> int:
    registry = kappa_fixed.load_m0_kappa_fixed_registry(registry_path)
    print(
        f"registry={registry.config_path.name} model_id={registry.model_id} "
        f"base={registry.base_registry_path.name} starts={len(registry.initializations)} "
        f"kappas={sorted({start.kappa for start in registry.initializations})}",
        flush=True,
    )
    for depth in (0, 2):
        state = _spawn_probe(depth)
        if not all(state.values()):
            raise RuntimeError(f"Spawn depth {depth} is missing setup: {state}")
        print(f"spawn_depth={depth} all_setup_present={sorted(state)}", flush=True)
    return 0


def _check_run(run: dict, where: str) -> None:
    if run.get("model_id") != kappa_fixed.MODEL_ID:
        raise RuntimeError(f"{where}: wrong model_id {run.get('model_id')}")
    for key in ("initial_raw_parameters", "best_raw_parameters"):
        if run[key][kappa_fixed.KAPPA_INDEX] != 0.0:
            raise RuntimeError(f"{where}: {key} has log(kappa) != 0")
    for key in ("initial_constrained_parameters", "best_constrained_parameters"):
        if key in run and run[key][kappa_fixed.KAPPA_INDEX] != kappa_fixed.FIXED_KAPPA:
            raise RuntimeError(f"{where}: {key} has kappa != 1")


def _check_manifest(path: Path) -> None:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    fingerprint = manifest.get("resume_fingerprint") or {}
    if manifest.get("status") != "complete" or "kappa_fixed_extension_sha256" not in fingerprint:
        raise RuntimeError(f"{path}: incomplete or written without the fixed-kappa fingerprint")


def verify(sliding_root: Path, single_root: Path) -> int:
    """Confirm every saved fit of this model has kappa exactly 1."""

    sliding = sliding_root.expanduser().resolve() / kappa_fixed.MODEL_ID
    single = single_root.expanduser().resolve() / kappa_fixed.MODEL_ID
    windows = runs = sessions = 0
    for result_path in sorted(sliding.glob(f"*/{WORKFLOW_DIRECTORY}/window_*/fit_result.json")):
        summary = json.loads(result_path.read_text(encoding="utf-8"))
        if len(summary["runs"]) != 8:
            raise RuntimeError(f"{result_path}: expected eight starts")
        for run in summary["runs"]:
            _check_run(run, f"{result_path} start {run.get('start_id')}")
            runs += 1
        _check_manifest(result_path.with_name("window_manifest.json"))
        windows += 1
    for result_path in sorted(single.glob(f"*/{WORKFLOW_DIRECTORY}/session_*/fine_tune_fit_result.json")):
        _check_run(json.loads(result_path.read_text(encoding="utf-8")), str(result_path))
        _check_manifest(result_path.with_name("single_session_manifest.json"))
        sessions += 1
    print(
        f"verify=ok windows={windows} window_starts={runs} fine_tuned_sessions={sessions} "
        "(every saved log(kappa) == 0 and kappa == 1)",
        flush=True,
    )
    return 0


def _option(arguments: list[str], name: str, default: str | None = None) -> str | None:
    for index, argument in enumerate(arguments):
        if argument.startswith(name + "="):
            return argument.split("=", 1)[1]
        if argument == name:
            if index + 1 >= len(arguments):
                raise SystemExit(f"{name} needs a value")
            return arguments[index + 1]
    return default


def main() -> int:
    arguments = sys.argv[1:]
    if arguments[:1] == ["check"]:
        registry_path = _option(arguments, "--registry")
        if registry_path is None:
            raise SystemExit("check requires --registry")
        return check(Path(registry_path))
    if arguments[:1] == ["verify"]:
        return verify(
            Path(_option(arguments, "--sliding-output-dir", "results_sliding_window")),
            Path(_option(arguments, "--single-output-dir", "results_single_session")),
        )
    if _option(arguments, "--workflow") != "full_session_matched":
        raise SystemExit(
            "Use --workflow full_session_matched (the workflow every M0 run used)"
        )
    if not all(process_state().values()):
        raise RuntimeError(f"Fixed-kappa setup is incomplete: {process_state()}")
    status = runner.main()
    if status == 0:
        verify(
            Path(_option(arguments, "--sliding-output-dir", "results_sliding_window")),
            Path(_option(arguments, "--single-output-dir", "results_single_session")),
        )
    return status


if __name__ == "__main__":
    raise SystemExit(main())
