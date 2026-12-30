#!/usr/bin/env python3
"""extra_tools/forced_best_train_nll.py with one more runner: M2 static
(scripts/run_m2_sliding_window.py, model M2_hmm_static_v1).

Nothing in forced_best_train_nll.py is edited: this wrapper adds
``m2_static`` to its RUNNERS table in-process and calls its unchanged main(),
so staging, the no-retraining guard (every fit_*all_initializations is
replaced by a function that raises), the lowest-training-NLL rule, the
NOT_STANDARD marker and the install step with backups are exactly the same
as for every other forced window.

The M2-static runner saves no fit_result.json for a no-winner window; the
tool then reads starts/multistart_summary.json, which carries all eight starts
with their recalculated training NLL and parameters.

Written 2026-12-08 for MC16 windows 41, 42, 43, 46 (no converged start), so the
6-mouse pooled Figure 25 can include M2 static. Usage is that of the original
tool, with --runner m2_static:

  python extra_tools/forced_best_train_nll_m2_static.py --runner m2_static \
      --data-adapter mc16_mc17 --windows 41 42 43 46 \
      --original-sliding-dir "$PWD/results_sliding_window" \
      --staging-dir "$PWD/extra_tools_output/forced_best_staging_m2_static_mc16" \
      -- --raw-data-root <MC16 raw> --registry config/m2_hmm_static_v1_mc16.json \
         --workflow full_session_matched --optimizer lbfgs --sliding-only --resume \
         --window-parallel-workers 1 --rolling-workers 1 --rolling-threads-per-worker 1

  python extra_tools/forced_best_train_nll_m2_static.py --install \
      --original-sliding-dir "$PWD/results_sliding_window" \
      --staging-dir "$PWD/extra_tools_output/forced_best_staging_m2_static_mc16"
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import forced_best_train_nll as tool  # noqa: E402

tool.RUNNERS["m2_static"] = "run_m2_sliding_window"

if __name__ == "__main__":
    raise SystemExit(tool.main())
