#!/usr/bin/env python3
"""Dispatch unchanged expanded runners with the verified YH24LG filename adapter.

This file must initialize the adapter at import time: spawned window and start
workers re-import the main script before loading the existing runner functions.
No model equations, feedback rules, optimizer settings or trial data are edited.
"""

from concurrent.futures import ProcessPoolExecutor
import importlib
import json
import multiprocessing
from pathlib import Path
import sys

from run_yh24lg_m0 import REPO, preparation

# key: (config stem, original runner module, original registry loader, workflow flag)
MODELS = {
    "pure_wsls": ("pure_wsls_v1", "run_pure_wsls_sliding_window", "load_pure_wsls_model_registry", True),
    "extended_wsls": ("extended_wsls_v1", "run_extended_wsls_sliding_window", "load_extended_wsls_model_registry", True),
    "pure_action": ("pure_action_v1", "run_pure_action_sliding_window", "load_pure_action_model_registry", True),
    "extended_action": ("extended_action_v1", "run_extended_action_sliding_window", "load_extended_action_model_registry", True),
    "m1_action_kernel": ("m1_action_kernel_v1", "run_m1_action_kernel_sliding_window", "load_m1_action_kernel_model_registry", False),
    "m1_stimulus_kernel": ("m1_stimulus_kernel_v1", "run_m1_stimulus_kernel_sliding_window", "load_m1_stimulus_kernel_model_registry", True),
    "m1_previous_action_bias": ("m1_previous_action_bias_v1", "run_m1_previous_action_bias_sliding_window", "load_m1_previous_action_bias_model_registry", False),
    "m1_previous_wsls_bias": ("m1_previous_wsls_bias_v1", "run_m1_previous_wsls_bias_sliding_window", "load_m1_previous_wsls_bias_model_registry", False),
    "m2_static": ("m2_hmm_static_v1", "run_m2_sliding_window", "load_m2_model_registry", True),
    "m2_dynamic": ("m2_dynamic_block_length_v1", "run_m2_dynamic_block_length_sliding_window", "load_m2_dynamic_block_length_model_registry", True),
    "m2_previous_wsls_bias": ("m2_dynamic_previous_wsls_bias_v1", "run_m2_dynamic_previous_wsls_bias_sliding_window", "load_m2_dynamic_previous_wsls_bias_model_registry", False),
    "m2_previous_action_bias": ("m2_dynamic_previous_action_bias_v1", "run_m2_dynamic_previous_action_bias_sliding_window", "load_m2_dynamic_previous_action_bias_model_registry", False),
    "m2_action_kernel_bias": ("m2_dynamic_action_kernel_bias_v1", "run_m2_dynamic_action_kernel_bias_sliding_window", "load_m2_dynamic_action_kernel_bias_model_registry", False),
    "pure_dynamic": ("pure_dynamic_block_length_v1", "run_pure_dynamic_block_length_sliding_window", "load_pure_dynamic_block_length_model_registry", True),
    "pure_static": ("pure_static_block_length_v1", "run_pure_static_block_length_sliding_window", "load_pure_static_block_length_model_registry", True),
}


def check_models(keys, depth=0):
    """Exercise original CLI/registry validation and adapter through nested spawn."""
    if depth:
        with ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            return pool.submit(check_models, keys, depth - 1).result()
    manifest = json.loads((REPO / "config/subjects/yh24lg_user_selected_sessions.json").read_text())
    raw = Path(manifest["raw_data_root"])
    first = raw / (manifest["session_ids"][0] + ".mat")
    metadata = preparation.parse_behavior_file_path(first)
    if metadata.mouse_id != "YH24LG" or metadata.session_id != manifest["session_ids"][0]:
        raise RuntimeError("YH24LG filename adapter did not reach spawned worker")
    checked = []
    for key in keys:
        stem, module_name, loader_name, workflow_flag = MODELS[key]
        module = importlib.import_module(module_name)
        registry_path = REPO / f"config/{stem}_yh24lg.json"
        registry = getattr(module, loader_name)(registry_path)
        if len(registry.initializations) != 8:
            raise RuntimeError(f"Expected eight registered starts for {key}")
        arguments = [
            module_name, "--raw-data-root", str(raw), "--registry", str(registry_path),
            "--sliding-output-dir", "results_sliding_window",
            "--single-output-dir", "results_single_session",
            "--window-parallel-workers", "4", "--rolling-workers", "8",
            "--rolling-threads-per-worker", "1", "--single-session-workers", "32",
            "--single-session-threads-per-worker", "1", "--optimizer", "lbfgs",
            "--resume", "--sliding-only",
        ]
        if workflow_flag:
            arguments += ["--workflow", "full_session_matched"]
        previous = sys.argv
        try:
            sys.argv = arguments
            args = module._parse_args()
        finally:
            sys.argv = previous
        if args.window_parallel_workers * args.rolling_workers * args.rolling_threads_per_worker != 32:
            raise RuntimeError(f"Incorrect CPU budget for {key}")
        checked.append(key)
    return checked


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--check-all":
        print(f"Checking all {len(MODELS)} registry/CLI combinations through two spawn levels...", flush=True)
        print("Validated: " + ", ".join(check_models(list(MODELS), depth=2)), flush=True)
    elif len(sys.argv) == 3 and sys.argv[1] == "--check-only":
        key = sys.argv[2]
        if key not in MODELS:
            raise SystemExit(f"Unknown model: {key}")
        print("Validated: " + ", ".join(check_models([key], depth=2)), flush=True)
    else:
        if len(sys.argv) < 2 or sys.argv[1] not in MODELS:
            raise SystemExit("Choose one model: " + ", ".join(MODELS))
        key = sys.argv.pop(1)
        module = importlib.import_module(MODELS[key][1])
        raise SystemExit(module.main())
