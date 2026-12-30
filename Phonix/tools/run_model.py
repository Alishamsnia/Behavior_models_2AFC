#!/usr/bin/env python3
"""Run one Phonix model for one mouse with the unchanged runner (new file only).

  python Phonix/tools/run_model.py MOUSE KEY --data-root DIR --results-root DIR [options]
  python Phonix/tools/run_model.py MOUSE KEY --print            # show the runner command only
  python Phonix/tools/run_model.py MOUSE windows                # number of sliding windows

Stage-1 keys fit all windows in one process (WINDOW_WORKERS x START_WORKERS
cores).  Stage-2 (M5) keys fit ONE window per call: pass --window-id N.
The data adapters are imported first, so every spawned worker (which
re-imports this main script) inherits them.
"""
from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phonix_adapters  # noqa: E402,F401  (must run before any data preparation)
from phonix_adapters import PHONIX  # noqa: E402
from phonix_models import MICE, MODELS, RAW_DIR  # noqa: E402

COHORT_SPLIT = "chronological_70_15_15_{low}_complete_20261222_v1"

# Spawned window/start workers re-import THIS file as __mp_main__ (not the runner). Some
# runners install their setup at import (e.g. the kappa-fixed launcher: objective hook,
# registry loader, resume fingerprint), so workers import the runner named in
# PHONIX_RUNNER (set by main() before the runner starts; inherited by every spawned
# process), exactly as if it were their main script. sys.argv is not yet restored here.
if __name__ != "__main__" and os.environ.get("PHONIX_RUNNER") in {m.runner for m in MODELS.values()}:
    importlib.import_module(os.environ["PHONIX_RUNNER"])


def registry_path(mouse: str, key: str) -> Path:
    return PHONIX / "config" / f"{MODELS[key].stem}_{mouse.lower()}.json"


def window_count(mouse: str) -> int:
    split = PHONIX / "config" / "splits" / (COHORT_SPLIT.format(low=mouse.lower()) + ".csv")
    with split.open() as handle:
        return sum(1 for _ in handle) - 1 - 12   # 9 train + 3 validation sessions precede the first test


def runner_argv(mouse: str, key: str, a: argparse.Namespace) -> list[str]:
    m = MODELS[key]
    argv = ["--raw-data-root", str(Path(a.data_root) / RAW_DIR[mouse]),
            "--registry", str(registry_path(mouse, key))]
    if m.kind == "m5":
        if a.window_id is None:
            raise SystemExit("stage-2 (M5) models run one window per call: pass --window-id N")
        argv += ["--source-results-dir", str(a.results_root), "--output-dir", str(a.results_root),
                 "--window-id", str(a.window_id), "--threads", "1",
                 "--overwrite" if a.overwrite else "--resume"]
        return argv
    argv += ["--sliding-output-dir", str(a.results_root),
             "--single-output-dir", str(Path(a.results_root).parent / "results_single_session_unused"),
             "--window-parallel-workers", str(a.window_workers), "--optimizer", "lbfgs",
             "--resume", "--sliding-only"]
    if m.kind == "m0":
        argv += ["--parallel-workers", str(a.start_workers), "--cpu-threads-per-worker", "1"]
    else:
        argv += ["--rolling-workers", str(a.start_workers), "--rolling-threads-per-worker", "1"]
    if m.workflow_flag:
        argv += ["--workflow", "full_session_matched"]
    if a.window_limit is not None:
        argv += ["--window-limit", str(a.window_limit)]
    return argv


def parse_window_set(text: str) -> tuple[int, int]:
    k, total = (int(x) for x in text.split("/"))
    if not 1 <= k <= total:
        raise SystemExit("--window-set must be k/K with 1 <= k <= K")
    return k, total


def install_window_subset(module, text: str) -> None:
    """Split one model x mouse over K jobs without touching the runner.

    In this process only, the runner's own ``build_sliding_windows`` result is
    narrowed to windows with (window_id - 1) % K == k - 1 (interleaved, so slow
    late-session windows are spread over all jobs), and the experiment-level
    global figures are skipped (they need every window). Each window is fitted
    exactly as in an unsplit run; afterwards ONE unsplit --finalize run (every
    window resume-skips) rewrites experiment_manifest.json and the global figures.
    """
    k, total = parse_window_set(text)
    original = module.build_sliding_windows

    def subset(*args, **kwargs):
        windows = original(*args, **kwargs)
        chosen = [w for w in windows if (w.window_id - 1) % total == k - 1]
        print(f"phonix_window_set={k}/{total} windows={[w.window_id for w in chosen]}", flush=True)
        return chosen

    module.build_sliding_windows = subset
    module._generate_sliding_global_figures = (
        lambda root, windows: print("phonix: global figures skipped in a split job "
                                    "(run --finalize once all windows are complete)", flush=True))


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[2] == "windows":
        print(window_count(sys.argv[1]))
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mouse", choices=MICE)
    ap.add_argument("key", choices=sorted(MODELS))
    ap.add_argument("--data-root", default="/home/ihsan/Desktop/data/Georgia_Tech/2AFC/Data/Behavior")
    ap.add_argument("--results-root", type=Path, default=PHONIX.parent / "results_sliding_window_phonix")
    ap.add_argument("--window-workers", type=int, default=3)
    ap.add_argument("--start-workers", type=int, default=8)
    ap.add_argument("--window-id", type=int)
    ap.add_argument("--window-limit", type=int, help="development/smoke limit (stage 1)")
    ap.add_argument("--overwrite", action="store_true", help="stage 2: refit an incomplete window")
    ap.add_argument("--window-set", help="stage 1 split: fit only windows k, k+K, k+2K, ... (k/K)")
    ap.add_argument("--finalize", action="store_true",
                    help="stage 1: unsplit --resume run after all split jobs; every window must "
                         "already be complete (refuses to fit), writes manifest + global figures")
    ap.add_argument("--print", action="store_true", help="print the runner command and exit")
    a = ap.parse_args()
    m = MODELS[a.key]
    argv = runner_argv(a.mouse, a.key, a)
    if a.print:
        print("python scripts/" + m.runner + ".py " + " ".join(argv))
        return 0
    if a.finalize:
        if m.kind == "m5" or a.window_set or a.window_limit:
            raise SystemExit("--finalize is an unsplit stage-1 run")
        root = Path(a.results_root) / m.model_id / a.mouse / "full_session_matched_v1"
        done = sum(1 for p in root.glob("window_*/window_manifest.json")
                   if '"status": "complete"' in p.read_text())
        need = window_count(a.mouse)
        if done != need:
            raise SystemExit(f"--finalize refused: {done}/{need} windows complete in {root}")
    module = importlib.import_module(m.runner)
    if a.window_set:
        if m.kind == "m5":
            raise SystemExit("--window-set is for stage 1; stage 2 already runs one window per task")
        install_window_subset(module, a.window_set)
    os.environ["PHONIX_RUNNER"] = m.runner
    sys.argv = [m.runner, *argv]
    result = module.main()
    return int(result or 0)


if __name__ == "__main__":
    raise SystemExit(main())
