#!/usr/bin/env python3
"""Run the isolated Pure_static_block_length_v1 9/3/1 sliding and per-session
experiment. Mirrors run_pure_dynamic_block_length_sliding_window.py (its
no-sensory sibling) -- the shared, model-agnostic windowing engine from
m0_sliding_window_v1, eight parallel starts per window, optional concurrent
windows, no-winner windows saved and skipped, optimizer-aware resume, and
matched single-session fine-tuning -- with the run-length, duration, and
truncation outputs removed (constant hazard, no run-length state). The
fine-tuning open-bound clamp and the saved analysis files are
M2_hmm_static_v1's own (run_m2_sliding_window.py). Defaults to the
full_session_matched workflow (the workflow every comparison result uses),
like Pure_action_v1's and Pure_dynamic_block_length_v1's runners."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
import multiprocessing
from pathlib import Path
import sys
import time
from typing import Any
import warnings

import pandas as pd
import torch


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
SCRIPTS_ROOT = Path(__file__).resolve().parent
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from _resume_staleness import (  # noqa: E402
    manifest_fingerprint_for_write,
    manifest_fingerprint_is_stale,
    result_registry_is_stale,
)
from m0_sensory_v1.model import LBFGSSettings  # noqa: E402
from pure_static_block_length_v1.analysis import (  # noqa: E402
    build_pure_static_block_length_trial_predictions,
    fitted_parameter_summary,
    save_pure_static_block_length_analysis_outputs,
)
from pure_static_block_length_v1.fit import (  # noqa: E402
    fit_pure_static_block_length_all_initializations,
    fit_pure_static_block_length_single_initialization,
)
from pure_static_block_length_v1.initialization import PureStaticBlockLengthInitializationSpec  # noqa: E402
from pure_static_block_length_v1.registry import load_pure_static_block_length_model_registry  # noqa: E402
from pure_static_block_length_v1.session import pure_static_block_length_session_trials_from_frame  # noqa: E402
from pure_static_block_length_sliding_window_v1 import (  # noqa: E402
    FULL_SESSION_MATCHED_WORKFLOW,
    LEGACY_PARTITIONED_WORKFLOW,
    PURE_STATIC_BLOCK_LENGTH_PARAMETER_NAMES,
    WORKFLOW_CHOICES,
    aggregate_pure_static_block_length_session_initializations,
    build_sliding_windows,
    clamp_fine_tune_initialization,
    figure_outputs_are_current,
    figure_ready,
    generate_global_prediction_figures,
    generate_identifiability_outputs,
    generate_pure_static_block_length_experiment_outputs,
    identifiability_outputs_are_current,
    match_window_winners_to_test_sessions,
    prediction_performance,
    prepare_sliding_data,
)


EXPERIMENT_ID = "Pure_static_block_length_sliding_9train_3validation_1test_two_complete_blocks_v1"
CPU_BUDGET = 32
NEUTRAL_HAZARD_RULE = "h_N=h_B/2; no additional parameter"


def _atomic_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit independent Pure_static_block_length_v1 in chronological 9/3/1 windows with "
            "eight starts, then fine-tune every session and score two held-out complete blocks."
        )
    )
    parser.add_argument("--raw-data-root", required=True, type=Path)
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--workflow", choices=WORKFLOW_CHOICES, default=FULL_SESSION_MATCHED_WORKFLOW)
    parser.add_argument("--sliding-output-dir", type=Path, default=Path("results_sliding_window"))
    parser.add_argument("--single-output-dir", type=Path, default=Path("results_single_session"))
    parser.add_argument("--optimizer", choices=("adam", "lbfgs", "hybrid"), default="lbfgs")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--adam-warmup-epochs", type=int, default=1000)
    parser.add_argument("--lbfgs-max-steps", type=int, default=250)
    parser.add_argument("--lbfgs-learning-rate", type=float, default=1.0)
    parser.add_argument("--lbfgs-history-size", type=int, default=10)
    parser.add_argument("--lbfgs-max-evaluations", type=int, default=20)
    parser.add_argument("--lbfgs-tolerance-grad", type=float, default=1e-9)
    parser.add_argument("--lbfgs-tolerance-change", type=float, default=1e-12)
    parser.add_argument("--rolling-workers", type=int, default=8)
    parser.add_argument("--rolling-threads-per-worker", type=int, default=4)
    parser.add_argument(
        "--window-parallel-workers", type=int, default=1,
        help=(
            "Concurrent rolling windows fitted at once. Each window still uses "
            "--rolling-workers optimizer-start processes, so total CPU usage is "
            "roughly window-parallel-workers x rolling-workers x rolling-threads-per-worker "
            "and must stay within the 32-CPU budget."
        ),
    )
    parser.add_argument("--single-session-workers", type=int, default=32)
    parser.add_argument("--single-session-threads-per-worker", type=int, default=1)
    parser.add_argument(
        "--identifiability-grid-points", type=int, default=0,
        help="Opt-in Pure_static_block_length ah/delta0 grid per fit; 0 disables, otherwise at least 3",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sliding-only", action="store_true")
    parser.add_argument("--single-only", action="store_true")
    parser.add_argument("--window-limit", type=int, default=None)
    args = parser.parse_args()
    if args.sliding_only and args.single_only:
        parser.error("--sliding-only and --single-only are mutually exclusive")
    positive = (
        args.adam_warmup_epochs, args.lbfgs_max_steps, args.lbfgs_learning_rate,
        args.lbfgs_history_size, args.lbfgs_max_evaluations,
        args.lbfgs_tolerance_grad, args.lbfgs_tolerance_change,
        args.rolling_workers, args.rolling_threads_per_worker,
        args.window_parallel_workers,
        args.single_session_workers, args.single_session_threads_per_worker,
    )
    if any(value <= 0 for value in positive):
        parser.error("All optimizer and worker controls must be positive")
    if (
        args.window_parallel_workers * min(args.rolling_workers, 8) * args.rolling_threads_per_worker
        > CPU_BUDGET
    ):
        parser.error(
            "window-parallel-workers x rolling worker allocation exceeds the "
            "32-CPU budget; reduce --window-parallel-workers, --rolling-workers, "
            "or --rolling-threads-per-worker"
        )
    if args.single_session_workers * args.single_session_threads_per_worker > CPU_BUDGET:
        parser.error("Single-session worker allocation exceeds the 32-CPU budget")
    if args.max_epochs is not None and args.max_epochs <= 0:
        parser.error("--max-epochs must be positive")
    if args.learning_rate is not None and args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if args.window_limit is not None and args.window_limit <= 0:
        parser.error("--window-limit must be positive")
    if args.window_limit is not None and not args.sliding_only:
        parser.error("--window-limit requires --sliding-only")
    if args.optimizer != "adam" and args.max_epochs is not None:
        parser.error("--max-epochs applies only to Adam")
    if args.optimizer == "lbfgs" and args.learning_rate is not None:
        parser.error("--learning-rate configures Adam, not pure L-BFGS")
    if args.identifiability_grid_points != 0 and args.identifiability_grid_points < 3:
        parser.error("--identifiability-grid-points must be 0 or at least 3")
    return args


def _lbfgs(args: argparse.Namespace | dict[str, Any]) -> LBFGSSettings:
    if isinstance(args, dict):
        return LBFGSSettings(**args)
    return LBFGSSettings(
        maximum_steps=args.lbfgs_max_steps,
        learning_rate=args.lbfgs_learning_rate,
        history_size=args.lbfgs_history_size,
        maximum_evaluations_per_step=args.lbfgs_max_evaluations,
        tolerance_grad=args.lbfgs_tolerance_grad,
        tolerance_change=args.lbfgs_tolerance_change,
    )


def _optimizer_settings_are_stale(result, args, registry) -> bool:
    """Compare effective settings for every active phase of every saved start.

    Saved fit records, rather than manifests, are authoritative. This also
    protects post-fit resume and no-winner/ineligible results. Inactive phase
    options and worker counts do not affect compatibility.
    """

    if result is None:
        return False
    options = vars(args) if isinstance(args, argparse.Namespace) else args
    strategy = options["optimizer"]
    requested = {"strategy": strategy, "backend": "torch", "full_batch": True}
    if strategy in {"adam", "hybrid"}:
        requested["adam"] = {
            "maximum_epochs": (
                options["adam_warmup_epochs"] if strategy == "hybrid" else
                registry.optimizer.maximum_epochs if options["max_epochs"] is None else
                options["max_epochs"]
            ),
            "initial_learning_rate": (
                registry.optimizer.initial_learning_rate if options["learning_rate"] is None
                else options["learning_rate"]
            ),
            "scheduler": "registered_reduce_on_plateau",
        }
    if strategy in {"lbfgs", "hybrid"}:
        requested["lbfgs"] = (
            _lbfgs(options["lbfgs"]) if "lbfgs" in options else _lbfgs(args)
        ).as_dict()
    runs = result.get("runs", [result])
    if not isinstance(runs, list) or not runs:
        return True
    for run in runs:
        saved = run.get("optimizer_settings")
        if not isinstance(saved, dict) or run.get("optimizer_strategy") != strategy:
            return True
        if any(saved.get(name) != value for name, value in requested.items()):
            return True
    return False


def _sessions(prepared, session_ids: tuple[str, ...], role: str, scope: str = "prefix"):
    return tuple(
        pure_static_block_length_session_trials_from_frame(
            prepared.frame(session_id, scope, role), split_role=role
        )
        for session_id in session_ids
    )


def _window_canonical(prepared, window, scope: str = "prefix") -> pd.DataFrame:
    frames = [
        prepared.frame(session_id, scope, "train")
        for session_id in window.training_session_ids
    ]
    frames.extend(
        prepared.frame(session_id, scope, "validation")
        for session_id in window.validation_session_ids
    )
    frames.append(prepared.frame(window.test_session_id, scope, "test"))
    return pd.concat(frames, ignore_index=True)


def _find_winner_run(summary: dict[str, Any]) -> dict[str, Any] | None:
    winner_id = summary.get("winner_start_id")
    if winner_id is None:
        return None
    return next(
        (run for run in summary.get("runs", []) if run.get("start_id") == winner_id),
        None,
    )


def _warn_no_winner(window) -> None:
    message = (
        f"Pure_static_block_length window={window.window_id:03d} has no converged "
        "winner among its eight starts; excluding it from session initialization "
        "and continuing with the remaining rolling windows."
    )
    warnings.warn(message, RuntimeWarning, stacklevel=2)
    print(f"window={window.window_id:03d} status=no_winner", flush=True)


def _record_winner(window, summary: dict[str, Any], winner_parameters: dict[int, list[float]]) -> None:
    winner = _find_winner_run(summary)
    if winner is None:
        _warn_no_winner(window)
        return
    winner_parameters[window.window_id] = list(winner["best_constrained_parameters"])


def _print_start_completion(window_id: int, result) -> None:
    print(
        f"window={window_id:03d} start={result.start_id:02d} "
        f"converged={result.converged} "
        f"train_nll={result.recalculated_best_training_mean_nll:.6f} "
        f"termination={result.termination_reason}",
        flush=True,
    )


def _continuous_single_session_predictions(
    prefix: pd.DataFrame,
    heldout: pd.DataFrame,
    raw_parameters,
    registry,
) -> pd.DataFrame:
    """Continue the three-state HMM belief across held-out blocks (static
    prototypes, no learned state beyond the belief itself)."""

    combined = pd.concat([prefix, heldout], ignore_index=True).sort_values("trial_index")
    if combined["session_id"].astype(str).nunique() != 1:
        raise ValueError("Continuous Pure_static_block_length prediction requires exactly one session")
    timeline = combined.copy()
    timeline["split_role"] = "train"
    predictions = build_pure_static_block_length_trial_predictions(
        timeline, raw_parameters, registry, allow_test=False,
    )
    predictions["split_role"] = predictions["experiment_partition"].map(
        {"prefix": "train", "heldout": "test"}
    )
    if predictions["split_role"].isna().any():
        raise ValueError("Single-session Pure_static_block_length predictions contain an unknown partition")
    return predictions.sort_values("trial_index").reset_index(drop=True)


def _optional_outputs_current(output: Path, args) -> bool:
    return identifiability_outputs_are_current(
        output / "pure_static_block_length_identifiability",
        grid_points=int(args.identifiability_grid_points),
    )


def _save_core_outputs(predictions: pd.DataFrame, summary: dict[str, Any], output: Path, metrics_name: str) -> None:
    save_pure_static_block_length_analysis_outputs(predictions, summary, output, test_unlocked=True)
    prediction_performance(predictions).to_csv(output / metrics_name, index=False)


def _save_predictions_and_outputs(
    predictions: pd.DataFrame,
    summary: dict[str, Any],
    best_constrained_parameters,
    output: Path,
    metrics_name: str,
) -> None:
    _save_core_outputs(predictions, summary, output, metrics_name)
    generate_pure_static_block_length_experiment_outputs(
        figure_ready(predictions), summary, best_constrained_parameters,
        output / "pure_static_m0_style_figures", output / "pure_static_figures",
    )


def _fit_window(prepared, window, registry, args, root: Path) -> dict[str, Any]:
    rolling_scope = "full" if args.workflow == FULL_SESSION_MATCHED_WORKFLOW else "prefix"
    output = root / window.directory_name
    result_path = output / "fit_result.json"
    manifest_path = output / "window_manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    current = (
        figure_outputs_are_current(output / "pure_static_m0_style_figures")
        and _optional_outputs_current(output, args)
    )
    previous_result = (
        json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else None
    )
    registry_stale = result_registry_is_stale(
        previous_result, registry
    ) or manifest_fingerprint_is_stale(previous, registry, SOURCE_ROOT)
    optimizer_stale = _optimizer_settings_are_stale(previous_result, args, registry)
    fit_stale = registry_stale or optimizer_stale
    if registry_stale:
        print(
            f"window={window.window_id:03d} status=resume_stale_registry "
            "(config/initialization/split checksum or source code changed "
            "since this fit was saved -- refitting instead of resuming)",
            flush=True,
        )
    if optimizer_stale:
        print(f"window={window.window_id:03d} status=resume_stale_optimizer (refitting)", flush=True)
    if (
        args.resume
        and previous_result is not None
        and previous.get("status") == "complete"
        and current
        and not fit_stale
    ):
        print(f"window={window.window_id:03d} status=resume_skip", flush=True)
        return previous_result

    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    resumed_postfit = args.resume and previous_result is not None and not fit_stale
    if resumed_postfit:
        print(f"window={window.window_id:03d} status=resume_postfit", flush=True)
        summary = previous_result
    else:
        train = _sessions(prepared, window.training_session_ids, "train", rolling_scope)
        validation = _sessions(prepared, window.validation_session_ids, "validation", rolling_scope)
        print(
            f"window={window.window_id:03d} "
            f"train={window.training_ranks[0]:03d}-{window.training_ranks[-1]:03d} "
            f"validation={window.validation_ranks[0]:03d}-{window.validation_ranks[-1]:03d} "
            f"test={window.test_rank:03d} starts={len(registry.initializations)} "
            f"cpu={min(args.rolling_workers, 8)}x{args.rolling_threads_per_worker}",
            flush=True,
        )
        fit = fit_pure_static_block_length_all_initializations(
            train, validation, registry,
            optimizer_strategy=args.optimizer,
            max_epochs_override=args.max_epochs,
            initial_learning_rate_override=args.learning_rate,
            adam_warmup_epochs=args.adam_warmup_epochs,
            lbfgs_settings=_lbfgs(args),
            parallel_workers=args.rolling_workers,
            cpu_threads_per_worker=args.rolling_threads_per_worker,
            output_directory=output / "starts",
            completion_callback=lambda result: _print_start_completion(window.window_id, result),
        )
        summary = fit.as_dict()
    if len(summary.get("runs", [])) != 8:
        raise RuntimeError("Every rolling Pure_static_block_length window must preserve all eight starts")
    _atomic_json(summary, result_path)
    winner = _find_winner_run(summary)
    elapsed = time.monotonic() - started
    if winner is None:
        _warn_no_winner(window)
        manifest = {
            "experiment_id": EXPERIMENT_ID, "workflow": args.workflow, "status": "no_winner",
            "resume_fingerprint": manifest_fingerprint_for_write(
                resumed_postfit, previous, registry, SOURCE_ROOT
            ),
            "model_id": registry.model_id, "mouse_id": prepared.mouse_id,
            **window.as_dict(),
            "registered_initialization_count": 8,
            "executed_start_ids": [run["start_id"] for run in summary["runs"]],
            "optimizer": args.optimizer, "winner_start_id": None,
            "selection_status": summary.get("selection_status"),
            "elapsed_seconds": previous.get("elapsed_seconds", elapsed),
            "latest_postfit_elapsed_seconds": elapsed,
            "resumed_from_saved_fit": resumed_postfit,
        }
        _atomic_json(manifest, manifest_path)
        return summary
    raw = winner["best_raw_parameters"]
    best = winner["best_constrained_parameters"]
    predictions = build_pure_static_block_length_trial_predictions(
        _window_canonical(prepared, window, rolling_scope), raw, registry, allow_test=True,
    )
    _save_predictions_and_outputs(predictions, summary, best, output, "split_and_session_metrics.csv")
    if args.identifiability_grid_points:
        generate_identifiability_outputs(
            _sessions(prepared, window.training_session_ids, "train", rolling_scope),
            raw, registry, output / "pure_static_block_length_identifiability",
            grid_points=args.identifiability_grid_points,
        )
    relevant = set((*window.training_session_ids, *window.validation_session_ids, window.test_session_id))
    rolling_audit = prepared.full_session_block_audit() if rolling_scope == "full" else prepared.block_audit
    rolling_audit.loc[rolling_audit["session_id"].astype(str).isin(relevant)].to_csv(
        output / "block_cut_audit.csv", index=False
    )
    fitted = fitted_parameter_summary(best)
    _atomic_json(
        {
            "experiment_id": EXPERIMENT_ID, "workflow": args.workflow, "status": "complete",
            "resume_fingerprint": manifest_fingerprint_for_write(
                resumed_postfit, previous, registry, SOURCE_ROOT
            ),
            "model_id": registry.model_id, "mouse_id": prepared.mouse_id,
            **window.as_dict(),
            "registered_initialization_count": 8,
            "executed_start_ids": [run["start_id"] for run in summary["runs"]],
            "optimizer": args.optimizer, "winner_start_id": summary["winner_start_id"],
            "winner_best_constrained_parameters": best,
            "winner_biased_hazard": fitted["biased_hazard"],
            "winner_subjective_prototypes": [fitted["theta_N"], fitted["theta_S"], fitted["theta_L"]],
            "neutral_hazard_rule": NEUTRAL_HAZARD_RULE,
            "rolling_test_scope": (
                "full_session" if args.workflow == FULL_SESSION_MATCHED_WORKFLOW
                else "retained prefix only; final two complete blocks and terminal block excluded"
            ),
            "identifiability_grid_points": args.identifiability_grid_points,
            "cpu_allocation": {
                "workers": min(args.rolling_workers, 8),
                "threads_per_worker": args.rolling_threads_per_worker,
                "maximum_threads": min(args.rolling_workers, 8) * args.rolling_threads_per_worker,
            },
            "elapsed_seconds": previous.get("elapsed_seconds", elapsed),
            "latest_postfit_elapsed_seconds": elapsed,
            "resumed_from_saved_fit": resumed_postfit,
        },
        manifest_path,
    )
    print(
        f"window={window.window_id:03d} winner={summary['winner_start_id']} "
        f"status=complete elapsed_s={elapsed:.1f}", flush=True,
    )
    return summary


def _initialize_window_worker(cpu_threads: int) -> None:
    torch.set_num_threads(cpu_threads)


def _run_windows(prepared, windows, registry, args: argparse.Namespace, root: Path) -> dict[int, list[float]]:
    winner_parameters: dict[int, list[float]] = {}
    workers = min(args.window_parallel_workers, len(windows), multiprocessing.cpu_count())
    print(f"rolling_window_jobs={len(windows)} window_parallel_workers={workers}", flush=True)
    if workers == 1:
        for window in windows:
            summary = _fit_window(prepared, window, registry, args, root)
            _record_winner(window, summary, winner_parameters)
    else:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=context,
            initializer=_initialize_window_worker, initargs=(args.rolling_threads_per_worker,),
        ) as executor:
            futures = {
                executor.submit(_fit_window, prepared, window, registry, args, root): window
                for window in windows
            }
            for future in as_completed(futures):
                window = futures[future]
                summary = future.result()
                _record_winner(window, summary, winner_parameters)
    completed = len(winner_parameters)
    print(
        f"rolling_windows_summary total={len(windows)} "
        f"winner_selected={completed} no_winner={len(windows) - completed}", flush=True,
    )
    return winner_parameters


def _single_session_ineligibility_reasons(run_record: dict[str, Any]) -> list[str]:
    return [] if bool(run_record.get("converged", False)) else ["not_converged"]


def _manifest_eligible_for_global_analysis(manifest: dict[str, Any]) -> bool:
    if "eligible_for_global_analysis" in manifest:
        return bool(manifest["eligible_for_global_analysis"])
    return bool(manifest.get("status") == "complete" and manifest.get("converged", False))


def _single_session_result_from_manifest(manifest: dict[str, Any], *, status: str) -> dict[str, Any]:
    return {
        "session_id": str(manifest["session_id"]),
        "chronological_rank": int(manifest["chronological_rank"]),
        "status": status,
        "fit_eligible": bool(manifest.get("fit_eligible", manifest.get("converged", False))),
        "eligible_for_global_analysis": _manifest_eligible_for_global_analysis(manifest),
        "ineligibility_reasons": list(manifest.get("ineligibility_reasons", [])),
        "converged": bool(manifest.get("converged", False)),
        "elapsed_seconds": float(manifest.get("elapsed_seconds", 0.0)),
    }


def _single_session_job(payload: dict[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(int(payload["threads_per_worker"]))
    registry = payload["registry"]
    prefix, heldout = payload["prefix"], payload["heldout"]
    output = Path(payload["output"])
    args = payload["optimizer_args"]
    row = payload["initialization"]
    source_values = [float(row[f"initial_{name}"]) for name in PURE_STATIC_BLOCK_LENGTH_PARAMETER_NAMES]
    values, adjusted_names = clamp_fine_tune_initialization(
        source_values,
        PURE_STATIC_BLOCK_LENGTH_PARAMETER_NAMES,
        parameter_epsilon=registry.parameter_epsilon,
        lapse_max=registry.lapse_max,
    )
    values = [float(value) for value in values]
    result_path = output / "fine_tune_fit_result.json"
    manifest_path = output / "single_session_manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    current = (
        figure_outputs_are_current(output / "pure_static_m0_style_figures")
        and _optional_outputs_current(output, argparse.Namespace(**args))
    )
    previous_result = (
        json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else None
    )
    registry_stale = result_registry_is_stale(
        previous_result, registry
    ) or manifest_fingerprint_is_stale(previous, registry, SOURCE_ROOT)
    optimizer_stale = _optimizer_settings_are_stale(previous_result, args, registry)
    initialization_stale = (
        previous_result is not None
        and previous_result.get("initial_constrained_parameters") != values
    )
    fit_stale = registry_stale or optimizer_stale or initialization_stale
    if fit_stale and previous_result is not None:
        print(
            f"session={payload['session_id']} status=resume_stale_fit "
            f"registry={registry_stale} optimizer={optimizer_stale} "
            f"initialization={initialization_stale} (refitting)", flush=True,
        )
    if payload["resume"] and previous_result is not None and not fit_stale:
        if previous.get("status") == "ineligible":
            return _single_session_result_from_manifest(previous, status="resume_skip_ineligible")
        if previous.get("status") == "complete" and current:
            return _single_session_result_from_manifest(previous, status="resume_skip")

    output.mkdir(parents=True, exist_ok=True)
    initialization = PureStaticBlockLengthInitializationSpec(
        start_id=1, source_m2_start_id=1,
        ell_short=values[0], ell_long=values[1], ah=values[2], delta0=values[3],
        purpose="sliding-window initialization for Pure_static_block_length session fine-tuning",
    )
    experimental_registry = replace(registry, initializations=(initialization,))
    started = time.monotonic()
    resumed_postfit = payload["resume"] and previous_result is not None and not fit_stale
    if resumed_postfit:
        run_record = previous_result
    else:
        train_session = pure_static_block_length_session_trials_from_frame(prefix, split_role="train")
        monitor_frame = prefix.copy()
        monitor_frame["split_role"] = "validation"
        monitor_session = pure_static_block_length_session_trials_from_frame(monitor_frame, split_role="validation")
        result = fit_pure_static_block_length_single_initialization(
            (train_session,), (monitor_session,), experimental_registry, initialization,
            optimizer_strategy=args["optimizer"], max_epochs_override=args["max_epochs"],
            initial_learning_rate_override=args["learning_rate"],
            adam_warmup_epochs=args["adam_warmup_epochs"], lbfgs_settings=_lbfgs(args["lbfgs"]),
        )
        run_record = result.as_dict()
        _atomic_json(run_record, result_path)
    summary = {
        "result_schema_version": "pure_static_block_length_single_session_fine_tune_v1",
        "model_id": registry.model_id, "mouse_id": payload["mouse_id"],
        "winner_start_id": 1, "runs": [run_record],
    }
    raw = run_record["best_raw_parameters"]
    best = run_record["best_constrained_parameters"]
    predictions = _continuous_single_session_predictions(prefix, heldout, raw, registry)
    provenance = dict(row)
    for key, value in list(provenance.items()):
        if pd.isna(value):
            provenance[key] = None
    provenance["fine_tune_initial_constrained_parameters"] = dict(
        zip(PURE_STATIC_BLOCK_LENGTH_PARAMETER_NAMES, values, strict=True)
    )
    provenance["open_bound_adjusted_parameters"] = list(adjusted_names)
    _atomic_json(provenance, output / "initialization_provenance.json")

    ineligibility_reasons = _single_session_ineligibility_reasons(run_record)
    eligible_for_global_analysis = not ineligibility_reasons
    if eligible_for_global_analysis:
        _save_predictions_and_outputs(predictions, summary, best, output, "prefix_and_heldout_metrics.csv")
        if args["identifiability_grid_points"]:
            generate_identifiability_outputs(
                (pure_static_block_length_session_trials_from_frame(prefix, split_role="train"),),
                raw, registry, output / "pure_static_block_length_identifiability",
                grid_points=int(args["identifiability_grid_points"]),
            )
        diagnostic_status = "complete"
    else:
        _save_core_outputs(predictions, summary, output, "prefix_and_heldout_metrics.csv")
        diagnostic_status = "skipped_ineligible_fit"

    fitted = fitted_parameter_summary(best)
    elapsed = time.monotonic() - started
    manifest = {
        "experiment_id": EXPERIMENT_ID, "workflow": payload["workflow"],
        "status": "complete" if eligible_for_global_analysis else "ineligible",
        "resume_fingerprint": manifest_fingerprint_for_write(
            resumed_postfit, previous, registry, SOURCE_ROOT
        ),
        "model_id": registry.model_id, "mouse_id": payload["mouse_id"],
        "session_id": payload["session_id"], "chronological_rank": payload["rank"],
        "fine_tune_scope": (
            "all blocks before the literal final two blocks"
            if payload["workflow"] == FULL_SESSION_MATCHED_WORKFLOW
            else "all blocks before the two held-out complete blocks"
        ),
        "heldout_scope": (
            "literal final two chronological blocks, including the terminal block"
            if payload["workflow"] == FULL_SESSION_MATCHED_WORKFLOW
            else "two complete blocks preceding ignored terminal block"
        ),
        "heldout_state_policy": (
            "continuous causal belief from prefix; heldout category feedback updates "
            "only subsequent heldout trials; static prototypes, no learning"
        ),
        "heldout_choices_used_for_parameter_updates": False,
        "validation_monitor": (
            "duplicate of training prefix for optimizer API reporting only; "
            "not an independent validation set and never controls updates"
        ),
        "initial_constrained_parameters": values,
        "source_window_constrained_parameters": source_values,
        "open_bound_adjusted_parameters": list(adjusted_names),
        "best_constrained_parameters": list(best),
        "best_biased_hazard": fitted["biased_hazard"],
        "derived_neutral_hazard": fitted["neutral_hazard"],
        "best_subjective_prototypes": [fitted["theta_N"], fitted["theta_S"], fitted["theta_L"]],
        "neutral_hazard_rule": NEUTRAL_HAZARD_RULE,
        "converged": bool(run_record["converged"]),
        "termination_reason": run_record["termination_reason"],
        "fit_eligible": eligible_for_global_analysis,
        "eligible_for_global_analysis": eligible_for_global_analysis,
        "ineligibility_reasons": ineligibility_reasons,
        "diagnostic_status": diagnostic_status,
        "ineligible_session_policy": (
            "retain fit, predictions, metrics, and provenance; skip figures and "
            "optional diagnostics and exclude from pooled analysis"
        ),
        "automatic_retry_policy": "none; preserve direct matched rolling-window initialization",
        "identifiability_grid_points": args["identifiability_grid_points"],
        "resumed_from_saved_fit": resumed_postfit,
        "elapsed_seconds": previous.get("elapsed_seconds", elapsed),
        "latest_postfit_elapsed_seconds": elapsed,
    }
    _atomic_json(manifest, manifest_path)
    return _single_session_result_from_manifest(
        manifest,
        status=(
            "ineligible" if not eligible_for_global_analysis
            else "resume_postfit" if resumed_postfit else "complete"
        ),
    )


def _fine_tune_all(prepared, registry, args, root: Path, initializations) -> None:
    optimizer_args = {
        "optimizer": args.optimizer, "max_epochs": args.max_epochs,
        "learning_rate": args.learning_rate, "adam_warmup_epochs": args.adam_warmup_epochs,
        "identifiability_grid_points": args.identifiability_grid_points,
        "lbfgs": {
            "maximum_steps": args.lbfgs_max_steps, "learning_rate": args.lbfgs_learning_rate,
            "history_size": args.lbfgs_history_size, "maximum_evaluations_per_step": args.lbfgs_max_evaluations,
            "tolerance_grad": args.lbfgs_tolerance_grad, "tolerance_change": args.lbfgs_tolerance_change,
        },
    }
    by_session = initializations.set_index("session_id")
    jobs = []
    prefix_scope = "final_two_prefix" if args.workflow == FULL_SESSION_MATCHED_WORKFLOW else "prefix"
    heldout_scope = "final_two_heldout" if args.workflow == FULL_SESSION_MATCHED_WORKFLOW else "heldout"
    for assignment in initializations.sort_values("chronological_rank").itertuples(index=False):
        session_id, rank = str(assignment.session_id), int(assignment.chronological_rank)
        jobs.append({
            "registry": registry, "mouse_id": prepared.mouse_id,
            "session_id": session_id, "rank": rank,
            "prefix": prepared.frame(session_id, prefix_scope, "train"),
            "heldout": prepared.frame(session_id, heldout_scope, "test"),
            "initialization": by_session.loc[session_id].to_dict(),
            "output": str(root / f"session_{rank:03d}_{session_id}"),
            "optimizer_args": optimizer_args,
            "threads_per_worker": args.single_session_threads_per_worker,
            "resume": args.resume, "workflow": args.workflow,
        })
    workers = min(args.single_session_workers, len(jobs), multiprocessing.cpu_count())
    print(
        f"single_session_jobs={len(jobs)} parallel_workers={workers} "
        f"threads_per_worker={args.single_session_threads_per_worker} "
        f"maximum_cpu_threads={workers * args.single_session_threads_per_worker}", flush=True,
    )
    results: list[dict[str, Any]] = []
    if workers == 1:
        for job in jobs:
            result = _single_session_job(job)
            results.append(result)
            print(f"session={result['session_id']} status={result['status']}", flush=True)
    else:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
            futures = {executor.submit(_single_session_job, job): job["session_id"] for job in jobs}
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                print(f"session={result['session_id']} status={result['status']}", flush=True)
    results.sort(key=lambda item: str(item["session_id"]))
    eligible_count = sum(bool(item["eligible_for_global_analysis"]) for item in results)
    _atomic_json(
        {
            "experiment_id": EXPERIMENT_ID, "model_id": registry.model_id,
            "mouse_id": prepared.mouse_id, "session_count": len(results),
            "eligible_session_count": eligible_count,
            "ineligible_session_count": len(results) - eligible_count,
            "global_analysis_policy": "include only sessions whose fine-tuning fit converged",
            "cpu_allocation": {
                "workers": workers, "threads_per_worker": args.single_session_threads_per_worker,
                "maximum_threads": workers * args.single_session_threads_per_worker,
            },
            "results": results,
        },
        root / "single_session_run_summary.json",
    )


def _generate_sliding_global_figures(root: Path, windows) -> None:
    sources = [(window.directory_name, root / window.directory_name / "trial_predictions.csv") for window in windows]
    manifest = generate_global_prediction_figures(sources, root / "global_figures", source_kind="sliding_windows")
    print(f"sliding_global_figures=complete sources={manifest['source_count']}", flush=True)


def _generate_single_global_figures(initializations, root: Path) -> None:
    sources: list[tuple[str, Path]] = []
    exclusions: list[dict[str, Any]] = []
    for assignment in initializations.sort_values("chronological_rank").itertuples(index=False):
        rank, session_id = int(assignment.chronological_rank), str(assignment.session_id)
        name = f"session_{rank:03d}_{session_id}"
        directory = root / name
        manifest_path = directory / "single_session_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        predictions_path = directory / "trial_predictions.csv"
        if _manifest_eligible_for_global_analysis(manifest) and predictions_path.is_file():
            sources.append((name, predictions_path))
        else:
            exclusions.append({
                "session_id": session_id, "chronological_rank": rank, "source_run_id": name,
                "manifest_status": manifest.get("status", "missing"),
                "ineligibility_reasons": manifest.get("ineligibility_reasons", ["missing_or_incomplete_manifest"]),
                "trial_predictions_available": predictions_path.is_file(),
            })
    selection = {
        "experiment_id": EXPERIMENT_ID, "source_kind": "single_session_fine_tuning",
        "eligibility_policy": "fine-tuning fit converged",
        "eligible_source_count": len(sources), "excluded_source_count": len(exclusions),
        "eligible_source_run_ids": [source_id for source_id, _ in sources],
        "excluded_sources": exclusions,
    }
    _atomic_json(selection, root / "single_session_global_selection.json")
    if not sources:
        print(
            f"single_session_global_figures=skipped eligible_sources=0 excluded_sources={len(exclusions)}",
            flush=True,
        )
        return
    manifest = generate_global_prediction_figures(
        sources, root / "global_figures", source_kind="single_session_fine_tuning_eligible_only",
    )
    manifest.update({
        "eligibility_policy": selection["eligibility_policy"],
        "excluded_source_count": len(exclusions), "excluded_sources": exclusions,
    })
    _atomic_json(manifest, root / "global_figures" / "global_figure_manifest.json")
    print(
        f"single_session_global_figures=complete eligible_sources={manifest['source_count']} "
        f"excluded_sources={len(exclusions)}", flush=True,
    )


def _load_window_for_single_only(path: Path, registry, args) -> dict[str, Any]:
    """Validate a saved rolling fit before using its winner or predictions.

    Apply the same registry and recorded-source checks as rolling resume.
    A legacy manifest without a source fingerprint retains the shared
    staleness policy: its source cannot be retrospectively verified.
    """

    if not path.is_file():
        raise FileNotFoundError(f"Missing completed Pure_static_block_length rolling result: {path}")
    summary = json.loads(path.read_text(encoding="utf-8"))
    manifest_path = path.parent / "window_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    if result_registry_is_stale(summary, registry) or manifest_fingerprint_is_stale(manifest, registry, SOURCE_ROOT):
        raise RuntimeError(
            f"Rolling registry or source has changed since this fit was saved: {path}. "
            "Run the rolling stage again before --single-only."
        )
    if _optimizer_settings_are_stale(summary, args, registry):
        raise RuntimeError(
            f"Rolling optimizer settings do not match this request: {path}. "
            "Run the rolling stage with the requested settings before --single-only."
        )
    return summary


def main() -> int:
    args = _parse_args()
    registry = load_pure_static_block_length_model_registry(args.registry)
    if len(registry.initializations) != 8:
        raise RuntimeError("Sliding Pure_static_block_length requires exactly eight registered initializations")
    prepared = prepare_sliding_data(args.raw_data_root, registry)
    windows = build_sliding_windows(prepared.assignments)
    workflow_suffix = "full_session_matched_v1" if args.workflow == FULL_SESSION_MATCHED_WORKFLOW else None
    sliding_root = args.sliding_output_dir.expanduser().resolve() / registry.model_id / prepared.mouse_id
    single_root = args.single_output_dir.expanduser().resolve() / registry.model_id / prepared.mouse_id
    if workflow_suffix is not None:
        sliding_root = sliding_root / workflow_suffix
        single_root = single_root / workflow_suffix
    sliding_root.mkdir(parents=True, exist_ok=True)
    prepared.assignments.to_csv(sliding_root / "chronological_sessions.csv", index=False)
    rolling_audit = prepared.full_session_block_audit() if args.workflow == FULL_SESSION_MATCHED_WORKFLOW else prepared.block_audit
    rolling_audit.to_csv(sliding_root / "all_session_block_cut_audit.csv", index=False)
    _atomic_json(
        {
            "experiment_id": EXPERIMENT_ID, "workflow": args.workflow, "model_id": registry.model_id,
            "mouse_id": prepared.mouse_id, "session_count": len(prepared.assignments),
            "window_count": len(windows), "training_sessions_per_window": 9,
            "validation_sessions_per_window": 3, "rolling_test_sessions_per_window": 1,
            "step_size_sessions": 1, "registered_initialization_count_per_window": 8,
            "parameter_order": list(PURE_STATIC_BLOCK_LENGTH_PARAMETER_NAMES),
            "hazard_initialization_aggregation": (
                "direct matched rolling-test window winner; no aggregation"
                if args.workflow == FULL_SESSION_MATCHED_WORKFLOW
                else "mean h_B across contributing winners, then ah=logit(mean h_B)"
            ),
            "prototype_initialization_aggregation": (
                "direct matched rolling-test window winner; no aggregation"
                if args.workflow == FULL_SESSION_MATCHED_WORKFLOW
                else "mean theta_L across contributing winners, then delta0=logit(mean theta_L); theta_S=1-theta_L"
            ),
            "prototype_policy": "static fitted (delta0), no learning",
            "readout_policy": "no sensory evidence; probability matching on prior_long then category-dependent lapse",
            "neutral_hazard_rule": NEUTRAL_HAZARD_RULE,
            "session_state_reset": "one-hot neutral independently per session",
            "terminal_block_policy": (
                "included_in_rolling_and_final_two_fine_tune_test"
                if args.workflow == FULL_SESSION_MATCHED_WORKFLOW else "right_censored_and_ignored"
            ),
            "heldout_policy": (
                "matched_test_sessions_only_literal_final_two_blocks"
                if args.workflow == FULL_SESSION_MATCHED_WORKFLOW else "two_preceding_observed_complete_blocks"
            ),
            "identifiability_grid_points": args.identifiability_grid_points,
            "cpu_budget": CPU_BUDGET,
            "rolling_cpu_allocation": {
                "workers": min(args.rolling_workers, 8), "threads_per_worker": args.rolling_threads_per_worker,
                "window_parallel_workers": args.window_parallel_workers,
            },
            "single_session_cpu_allocation": {
                "workers": args.single_session_workers, "threads_per_worker": args.single_session_threads_per_worker,
            },
            "source_files": list(prepared.source_files), "source_sha256": list(prepared.source_sha256),
        },
        sliding_root / "experiment_manifest.json",
    )
    selected_windows = windows[:args.window_limit] if args.window_limit else windows
    winner_parameters: dict[int, list[float]] = {}
    if not args.single_only:
        winner_parameters = _run_windows(prepared, selected_windows, registry, args, sliding_root)
        succeeded_windows = [window for window in selected_windows if window.window_id in winner_parameters]
        if not succeeded_windows:
            raise RuntimeError("No Pure_static_block_length rolling window produced an eligible winner; cannot proceed")
        _generate_sliding_global_figures(sliding_root, succeeded_windows)
        if args.window_limit is not None:
            print("Sliding Pure_static_block_length development subset complete; session stage skipped.", flush=True)
            return 0
    if args.sliding_only:
        return 0
    if args.single_only:
        for window in windows:
            path = sliding_root / window.directory_name / "fit_result.json"
            summary = _load_window_for_single_only(path, registry, args)
            _record_winner(window, summary, winner_parameters)
        succeeded_windows = [window for window in windows if window.window_id in winner_parameters]
        if not succeeded_windows:
            raise RuntimeError("No Pure_static_block_length rolling window produced an eligible winner; cannot proceed")
        _generate_sliding_global_figures(sliding_root, succeeded_windows)

    if args.workflow == FULL_SESSION_MATCHED_WORKFLOW:
        initializations = match_window_winners_to_test_sessions(
            prepared.assignments, succeeded_windows, winner_parameters, PURE_STATIC_BLOCK_LENGTH_PARAMETER_NAMES
        )
        initialization_filename = "matched_window_test_initializations.csv"
        block_audit = prepared.final_two_block_audit()
    else:
        initializations = aggregate_pure_static_block_length_session_initializations(
            prepared.assignments, succeeded_windows, winner_parameters,
        )
        initialization_filename = "session_window_mean_initializations.csv"
        block_audit = prepared.block_audit
    single_root.mkdir(parents=True, exist_ok=True)
    initializations.to_csv(single_root / initialization_filename, index=False)
    block_audit.to_csv(single_root / "all_session_block_cut_audit.csv", index=False)
    _fine_tune_all(prepared, registry, args, single_root, initializations)
    _generate_single_global_figures(initializations, single_root)
    print(
        f"experiment=complete sliding_results={sliding_root} single_session_results={single_root}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
