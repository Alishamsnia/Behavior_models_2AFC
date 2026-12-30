#!/usr/bin/env python3
"""LOCAL step between stage 1 and stage 2: force the lowest-training-NLL start
for windows that finished all 8 starts without a converged winner (new file).

It reuses, unchanged, the rule of extra_tools/list_no_winner.py and the tool
extra_tools/forced_best_train_nll.py (no retraining; stage, then install with
*_original_no_winner.json backups), pointed at the Phonix results and configs,
with the Phonix data adapters loaded first.

  python Phonix/tools/force_best.py list    MOUSE KEY
  python Phonix/tools/force_best.py stage   MOUSE KEY [--windows ...]   # default: all listed no-winner windows
  python Phonix/tools/force_best.py install                             # copies every staged window into place

Only the M5 source models are supported (the forced tool's registered runners).
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phonix_adapters  # noqa: E402,F401  (before any runner/data preparation)
from phonix_adapters import PHONIX, REPO  # noqa: E402
from phonix_models import MICE, MODELS, RAW_DIR  # noqa: E402
from run_model import registry_path  # noqa: E402

FORCED_RUNNER = {"sensory_donor": "m0", "sensory_action": "m1_action", "sensory_wsls": "m1_stimulus",
                 "sensory_dynamic": "m2_dynamic", "action_history": "extended_action",
                 "wsls_history": "extended_wsls", "dynamic": "pure_dynamic"}
RESULTS = REPO / "results_sliding_window_phonix"
STAGING = PHONIX / "forced_best_staging"
DATA = Path("/home/ihsan/Desktop/data/Georgia_Tech/2AFC/Data/Behavior")


def no_winner_windows(mouse: str, key: str) -> tuple[list[int], list[int]]:
    """Same rule as extra_tools/list_no_winner.py, on the Phonix results root."""
    root = RESULTS / MODELS[key].model_id / mouse / "full_session_matched_v1"
    ids, unfinished = [], []
    for window in sorted(root.glob("window_*")):
        if not window.is_dir():
            continue
        wid = int(window.name.split("_")[1])
        manifest = window / "window_manifest.json"
        if manifest.is_file() and json.loads(manifest.read_text()).get("status") == "complete":
            continue
        path = next((p for p in (window / "fit_result.json", window / "starts" / "multistart_summary.json")
                     if p.is_file()), None)
        summary = json.loads(path.read_text()) if path else None
        if summary and len(summary.get("runs", [])) == 8 and summary.get("winner_start_id") is None:
            ids.append(wid)
        else:
            unfinished.append(wid)
    return ids, unfinished


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("list", "stage", "install"))
    ap.add_argument("mouse", nargs="?", choices=MICE)
    ap.add_argument("key", nargs="?", choices=sorted(FORCED_RUNNER))
    ap.add_argument("--windows", type=int, nargs="+")
    ap.add_argument("--data-root", type=Path, default=DATA)
    a = ap.parse_args()
    sys.path.insert(0, str(REPO / "extra_tools"))
    forced = importlib.import_module("forced_best_train_nll")
    if a.command == "install":
        sys.argv = ["forced_best_train_nll", "--install", "--original-sliding-dir", str(RESULTS),
                    "--staging-dir", str(STAGING)]
        return int(forced.main() or 0)
    if not (a.mouse and a.key):
        ap.error("list/stage need MOUSE and KEY")
    ids, unfinished = no_winner_windows(a.mouse, a.key)
    if a.command == "list":
        print(" ".join(map(str, ids)))
        if unfinished:
            print(f"not complete and not a clean no-winner (unfinished?): {unfinished}", file=sys.stderr)
        return 0
    windows = a.windows or ids
    if not windows:
        print(f"{a.mouse} {a.key}: nothing to force")
        return 0
    m = MODELS[a.key]
    runner_args = ["--raw-data-root", str(a.data_root / RAW_DIR[a.mouse]),
                   "--registry", str(registry_path(a.mouse, a.key)), "--sliding-only", "--resume"]
    if m.workflow_flag:
        runner_args += ["--workflow", "full_session_matched"]
    sys.argv = ["forced_best_train_nll", "--runner", FORCED_RUNNER[a.key],
                "--windows", *map(str, windows), "--original-sliding-dir", str(RESULTS),
                "--staging-dir", str(STAGING), "--", *runner_args]
    return int(forced.main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
