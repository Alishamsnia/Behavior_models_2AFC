#!/usr/bin/env python3
"""Check, run or verify Pure_bias_v1 for one subject.

    python extra_tools/run_pure_bias.py MOUSE check
    python extra_tools/run_pure_bias.py MOUSE run [runner arguments]
    python extra_tools/run_pure_bias.py MOUSE verify

Same subject handling as the two-rate WSLS dispatcher: importing
``run_mc16_mc17`` installs the MC16/MC17 and YH24LG file adapters (MC06/07/08
fall through to the original preparation), and because it happens at import
time it also reaches the spawned window/start/session workers.

``verify`` checks every finished window against the closed-form optimum.
Pure_bias predicts p(long | c) = 0.5 + (1 - ell_c)(q - 0.5), so p(long | short)
and p(long | long) can take any values on one common side of 0.5. The best
training NLL is therefore the Bernoulli NLL at the observed per-category
long-choice rates, with one rate pinned to 0.5 if the two lie on opposite
sides. A converged window's winner must reach this value up to optimizer
tolerance.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
for directory in ("src", "scripts", "extra_tools", "isolated_models"):
    sys.path.insert(0, str(REPO / directory))

import run_mc16_mc17 as legacy_adapter  # noqa: E402  (installs subject adapters, also in workers)

MICE = ("MC06", "MC07", "MC08", "MC16", "MC17", "YH24LG")
MODEL_ID = "Pure_bias_v1"
DATA = legacy_adapter.DATA
VERIFY_TOLERANCE = 1e-6


def registry_path(mouse: str) -> Path:
    if mouse not in MICE:
        raise ValueError(f"Unknown subject: {mouse}")
    suffix = "" if mouse == "MC08" else "_" + mouse.lower()
    return REPO / f"isolated_models/config/pure_bias_v1{suffix}.json"


def raw_root(mouse: str) -> Path:
    if mouse not in MICE:
        raise ValueError(f"Unknown subject: {mouse}")
    if mouse in ("MC06", "MC07", "MC08"):
        return DATA / f"SCHR_{mouse}"
    return DATA / (mouse if mouse == "YH24LG" else f"{mouse}_SChR")


def _runner():
    import run_pure_bias_sliding_window as runner
    return runner


def check_subject(mouse: str) -> dict:
    runner = _runner()
    registry = runner.load_pure_bias_model_registry(registry_path(mouse))
    prepared = runner.prepare_sliding_data(raw_root(mouse), registry)
    windows = runner.build_sliding_windows(prepared.assignments)
    frame = prepared.canonical_trials
    valid = frame["choice_long"].isin([0, 1]) & frame["category_long"].isin([0, 1])
    return {
        "mouse_id": mouse, "model_id": registry.model_id,
        "registry": str(registry.config_path.relative_to(REPO)),
        "sessions": len(prepared.assignments), "windows": len(windows),
        "starts_per_window": len(registry.initializations),
        "valid_trials": int(valid.sum()),
        "starts": [start.as_dict() for start in registry.initializations],
    }


def _bernoulli_nll(k: float, n: float, p: float) -> float:
    total = 0.0
    if k:
        total -= k * math.log(p)
    if n - k:
        total -= (n - k) * math.log1p(-p)
    return total


def closed_form_mean_nll(counts: dict[int, tuple[int, int]]) -> float:
    """Best pooled mean NLL; counts[c] = (long choices, valid trials) for category c."""

    totals = []
    for side in ("long", "short"):
        nll = 0.0
        for k, n in counts.values():
            if n == 0:
                continue
            rate = k / n
            p = max(rate, 0.5) if side == "long" else min(rate, 0.5)
            nll += _bernoulli_nll(k, n, p)
        totals.append(nll)
    trials = sum(n for _, n in counts.values())
    return min(totals) / trials


def _category_counts(sessions) -> dict[int, tuple[int, int]]:
    counts = {0: [0, 0], 1: [0, 0]}
    for session in sessions:
        choice = session.choice_long.detach().cpu().numpy()
        category = session.category_long.detach().cpu().numpy()
        for c in (0, 1):
            mask = (category == c) & ((choice == 0) | (choice == 1))
            counts[c][0] += int((choice[mask] == 1).sum())
            counts[c][1] += int(mask.sum())
    return {c: tuple(value) for c, value in counts.items()}


def verify_subject(mouse: str) -> int:
    """Check every window: complete, current, 8 starts, winner equals closed form."""

    runner = _runner()
    registry = runner.load_pure_bias_model_registry(registry_path(mouse))
    prepared = runner.prepare_sliding_data(raw_root(mouse), registry)
    windows = runner.build_sliding_windows(prepared.assignments)
    root = REPO / "results_sliding_window" / MODEL_ID / mouse / "full_session_matched_v1"
    problems = 0
    worst = 0.0
    ridges = 0
    for window in windows:
        directory = root / window.directory_name
        manifest_path = directory / "window_manifest.json"
        result_path = directory / "fit_result.json"
        if not manifest_path.is_file() or not result_path.is_file():
            print(f"MISSING window {window.window_id:03d}", flush=True)
            problems += 1
            continue
        manifest = json.loads(manifest_path.read_text())
        summary = json.loads(result_path.read_text())
        stale = (runner.result_registry_is_stale(summary, registry)
                 or runner.manifest_fingerprint_is_stale(manifest, registry, runner.SOURCE_ROOT)
                 or runner.fit_artifact_is_stale(result_path, summary, manifest))
        if manifest.get("status") != "complete" or stale or len(summary.get("runs", [])) != 8:
            print(f"NOT CURRENT window {window.window_id:03d} status={manifest.get('status')} "
                  f"stale={stale} runs={len(summary.get('runs', []))}", flush=True)
            problems += 1
            continue
        winner = runner._winner(summary)
        train = runner._sessions(prepared, window.training_session_ids, "train", "full")
        expected = closed_form_mean_nll(_category_counts(train))
        gap = winner["recalculated_best_training_mean_nll"] - expected
        worst = max(worst, abs(gap))
        ridges += bool(summary.get("identifiability_ridge_detected"))
        if gap > VERIFY_TOLERANCE or gap < -1e-9:
            print(f"MISMATCH window {window.window_id:03d} fitted={winner['recalculated_best_training_mean_nll']:.10f} "
                  f"closed_form={expected:.10f} gap={gap:.2e}", flush=True)
            problems += 1
    print(json.dumps({
        "mouse_id": mouse, "windows": len(windows), "problems": problems,
        "max_abs_gap_to_closed_form": worst, "windows_with_identifiability_ridge_flag": ridges,
    }, indent=2), flush=True)
    return 1 if problems else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mouse", choices=MICE)
    parser.add_argument("command", choices=("check", "run", "verify"))
    args, extra = parser.parse_known_args()
    if args.command != "run" and extra:
        parser.error(f"{args.command} accepts no runner options")
    if args.command == "check":
        print(json.dumps(check_subject(args.mouse), indent=2), flush=True)
        return 0
    if args.command == "verify":
        return verify_subject(args.mouse)
    runner = _runner()
    sys.argv = [runner.__name__, "--raw-data-root", str(raw_root(args.mouse)),
                "--registry", str(registry_path(args.mouse)),
                "--workflow", "full_session_matched", *extra]
    return runner.main()


if __name__ == "__main__":
    raise SystemExit(main())
