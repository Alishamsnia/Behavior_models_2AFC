#!/usr/bin/env python3
"""Check a staged forced-best window: its winner must be the start with the lowest
training NLL among the original 8 starts. Usage: check_forced.py STAGED_FIT ORIGINAL_FIT
- STAGED_FIT files nested inside a window's starts/ folder are per-start copies, not the
  window result: they are skipped (exit 0).
- If ORIGINAL_FIT does not exist, the window's starts/multistart_summary.json is used
  (runners that raise on no-winner save only that file)."""
import json
import sys
from pathlib import Path

staged_path, original_path = Path(sys.argv[1]), Path(sys.argv[2])
if "starts" in staged_path.parent.parts:
    sys.exit(0)
if not original_path.is_file():
    original_path = original_path.parent / "starts" / "multistart_summary.json"
staged = json.loads(staged_path.read_text())
original = json.loads(original_path.read_text())


def nll(run):
    for key in ("recalculated_best_training_mean_nll", "best_fresh_training_mean_nll", "best_training_mean_nll"):
        if run.get(key) is not None:
            return run[key]
    return float("inf")


best = min(original["runs"], key=nll)
ok = staged.get("winner_start_id") == best["start_id"]
print(staged_path.parent.name[:10], "staged", staged.get("winner_start_id"), "lowest", best["start_id"],
      "%.6f" % nll(best), "ok" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
