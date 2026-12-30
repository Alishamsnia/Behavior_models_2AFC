"""Run hazard_rise_sessions.py unchanged on the complete-session cohort fitted on Phoenix (7 mice, all windows).

Only inputs and output names change; the selection rules, threshold (dh >= 0.07) and figures are the
original module's. Note: some fixed explanatory text in the PDF (e.g. "204 windows", "mostly from MC08")
was written for the 6-mouse run and is not updated here.

Inputs : results_sliding_window_phonix/M2_dynamic_block_length_v1/<mouse>/full_session_matched_v1/window_*
Outputs: results_post_analysis/expanded_model_comparison/pooled/hazard_rise_sessions_7mice_phonix/
  model_parameters_m2_dynamic_7mice_phonix_windows.csv (parameter table, same format as the 6-mouse one),
  hazard_rise_sessions.pdf, selected_test_sessions.csv, selected_training_sessions.csv, window_hazard_rise.csv

  python post_analysis/expanded_model_comparison/hazard_rise_sessions/hazard_rise_sessions_7mice_phonix.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "extra_tools"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from post_analysis.expanded_model_comparison import pooled_parameter_pages as ppp  # noqa: E402
from post_analysis.expanded_model_comparison.config import WORKFLOW_DIRECTORY  # noqa: E402
from post_analysis.expanded_model_comparison.hazard_rise_sessions import hazard_rise_sessions as hrs  # noqa: E402

ROOT = REPO / "results_sliding_window_phonix"
MICE = ("MC06", "MC07", "MC08", "YH24LG", "MC16", "MC17", "MC15")
EXPECTED_WINDOWS = {"MC06": 125, "MC07": 129, "MC08": 129, "MC15": 9, "MC16": 66, "MC17": 17, "YH24LG": 30}
OUT = REPO / "results_post_analysis" / "expanded_model_comparison" / "pooled" / "hazard_rise_sessions_7mice_phonix"
PARAMETER_CSV = OUT / "model_parameters_m2_dynamic_7mice_phonix_windows.csv"
LABEL = "sensory_learnRatio_learnDynamicBlockSwitch_lapse"


def build_parameter_table() -> pd.DataFrame:
    rows = []
    for mouse in MICE:
        root = ROOT / hrs.MODEL_DIRECTORY / mouse / WORKFLOW_DIRECTORY
        windows = sorted(root.glob("window_*"))
        if len(windows) != EXPECTED_WINDOWS[mouse]:
            raise ValueError(f"{mouse}: {len(windows)} windows, expected {EXPECTED_WINDOWS[mouse]}")
        for window_dir in windows:
            window_id = int(re.match(r"window_(\d+)_", window_dir.name).group(1))
            values = ppp._standard_values(hrs.MODEL_ID, window_dir)
            converged = ppp._converged(hrs.MODEL_ID, window_dir)
            rows += [dict(model_id=hrs.MODEL_ID, label=LABEL, subject=mouse, window_id=window_id,
                          parameter=name, value=value, converged=converged) for name, value in values.items()]
    frame = pd.DataFrame(rows)
    if not np.isfinite(frame["value"]).all():
        raise ValueError("non-finite parameter values")
    frame["kind"] = "fitted"
    return ppp.add_derived(frame)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    build_parameter_table().to_csv(PARAMETER_CSV, index=False)
    hrs.RESULTS_SLIDING_ROOT = ROOT
    hrs.PARAMETER_CSV = PARAMETER_CSV
    hrs.OUT = OUT
    hrs.MICE = MICE
    hrs.STYLE = {**hrs.STYLE, "MC15": ("#000000", "X")}
    hrs.main()


if __name__ == "__main__":
    main()
