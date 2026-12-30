#!/usr/bin/env python3
"""Pooled Figure 25 for 22 models x 6 mice (MC06, MC07, MC08, YH24LG, MC16,
MC17; 204 held-out sessions).

Same pages, statistics, layout fixes and overlap checks as
extra_tools/fig25_pooled_22models.py (which wraps fig25_pooled_20models.py);
nothing in those files is edited. Differences from the 22-model figure:

* two more mice: MC16 (66 windows) and MC17 (10 windows);
* removed: the two M2 dynamic models with a single-trial bias
  (m2_dynamic_wsls_bias, m2_dynamic_repetition_bias);
* added: the full M5 joint model with kappa fixed to 1
  (M5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1), next to the free-kappa
  full model;
* added: Pure_bias_v1 (internal bias kappa + lapse only; no sensory, no
  history) as the first model, in its own "internal bias only" class;
* block-length sensitivity panels show only L < 10 (MC17 has 10 test
  sessions and blocks never cross mice); the primary L=5 and TOST L=9 tests
  are unchanged;
* kappa = 1 removes the internal bias, so both kappa-fixed models are labelled
  with "noInternalBias" instead of "kappaFixed1".

Outputs go to the same folder (pooled/model_comparison/) under new names, so
the existing 4-mouse files are untouched:

  fig25_block_bootstrap_document_and_hybrid_pooled_6mice_22models.pdf
  fig25_pooled_6mice_22models_{pairwise,equivalence,mean_test_nll}.csv
  fig25_pooled_6mice_22models_grant_panels_AB.{pdf,png}

No model is retrained.

  python extra_tools/fig25_pooled_6mice.py [--replicates N] [--only both|main|grant]
"""

from __future__ import annotations

import shutil
import sys
from dataclasses import replace
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT / "extra_tools"))

import numpy as np  # noqa: E402

from post_analysis.expanded_model_comparison import block_bootstrap_figures as bbf  # noqa: E402
import fig25_pooled  # noqa: E402
import fig25_pooled_20models as base  # noqa: E402
import fig25_pooled_22models as models22  # noqa: E402
from post_analysis.expanded_model_comparison.config import ExpandedModelSpec  # noqa: E402

MICE = ("MC06", "MC07", "MC08", "YH24LG", "MC16", "MC17")
EXPECTED_WINDOWS = {"MC06": 32, "MC07": 30, "MC08": 30, "YH24LG": 36, "MC16": 66, "MC17": 10}
EXPECTED_SESSIONS = sum(EXPECTED_WINDOWS.values())  # 204

TAG = "6mice_22models"
OUTPUT_DIR = fig25_pooled.OUTPUT_DIR  # pooled/model_comparison (same folder, new names)
MAIN_PDF = f"fig25_block_bootstrap_document_and_hybrid_pooled_{TAG}.pdf"
CSV_NAMES = {  # name written by fig25_pooled.generate -> new name
    "fig25_pooled_pairwise.csv": f"fig25_pooled_{TAG}_pairwise.csv",
    "fig25_pooled_equivalence.csv": f"fig25_pooled_{TAG}_equivalence.csv",
    "fig25_pooled_mean_test_nll.csv": f"fig25_pooled_{TAG}_mean_test_nll.csv",
}
GRANT_STEM = f"fig25_pooled_{TAG}_grant_panels_AB"

DROPPED = ("m2_dynamic_wsls_bias", "m2_dynamic_repetition_bias")
FULL_KAPPA_FIXED = base._new(
    "m5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1",
    "M5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1",
    "sensory_(actionHistory_wslsHistory_learnRatio_learnDynamicBlockSwitch)_noInternalBias_lapse",
    "m5_joint",
)

BIAS_GROUP = "bias_only"
BIAS_GROUP_COLOR = "#555555"
BIAS_GROUP_NAME = "Internal bias only (no sensory, no history)"
PURE_BIAS = ExpandedModelSpec(
    "pure_bias", "Pure_bias_v1", "internalBias_lapse", "internalBias_lapse",
    BIAS_GROUP, BIAS_GROUP, (), BIAS_GROUP_COLOR,
)


def _specs():
    out = [PURE_BIAS]
    for spec in models22.MODEL_SPECS:
        if spec.model_id in DROPPED:
            continue
        if spec.model_id == "m0_sensory_kappa_fixed_1":
            spec = replace(spec, label="sensory_noInternalBias_lapse", short_label="sensory_noInternalBias_lapse")
        out.append(spec)
        if spec.model_id == "m5_joint_dynamic_wslsHist_action_hist":
            out.append(FULL_KAPPA_FIXED)
    return tuple(out)


MODEL_SPECS = _specs()
MODEL_BY_ID = {spec.model_id: spec for spec in MODEL_SPECS}
MODEL_ORDER = tuple(spec.model_id for spec in MODEL_SPECS)
if len(MODEL_ORDER) != 22 or len(set(MODEL_ORDER)) != 22:
    raise RuntimeError("expected 22 distinct models")

# Page-1 left column (ranking A, trajectory, ACF, sensitivity). Panel A is a
# little taller than in the 22-model figure: the full model without internal
# bias has a three-line label.
LEFT_HEIGHT_RATIOS = (2.5, 0.55, 0.36, 0.55)

# Six mice in the chronology panels: the four existing styles plus two more.
MOUSE_STYLES = base.MOUSE_STYLES + (
    {"color": "#999999", "marker": "v", "linestyle": (0, (5, 1, 1, 1))},
    {"color": "#3A3A3A", "marker": "P", "linestyle": (0, (1, 1))},
)


def load_pooled_scores(mice):
    per_mouse = {mouse: base.load_mouse(mouse) for mouse in mice}
    pooled = bbf.LoadedScores(
        matrix=np.vstack([s.matrix for s in per_mouse.values()]),
        model_ids=MODEL_ORDER,
        test_ranks=np.concatenate([s.test_ranks for s in per_mouse.values()]),
        trial_counts=np.concatenate([s.trial_counts for s in per_mouse.values()]),
        strata=tuple(len(s.matrix) for s in per_mouse.values()),
    )
    if len(pooled.matrix) != EXPECTED_SESSIONS:
        raise ValueError(f"expected {EXPECTED_SESSIONS} held-out sessions, got {len(pooled.matrix)}")
    return pooled, per_mouse


def _limit_block_lengths(mice) -> None:
    """A moving block must be shorter than every mouse's session count (blocks
    never cross mice). MC17 has 10 test sessions, so the sensitivity panels
    keep only L < 10 (guide 3,4,5,7; hybrid 3,4,5,7,9). The primary L=5 and the
    TOST L=9 are unchanged. The omission is written under each panel."""
    smallest_mouse = min(mice, key=lambda mouse: EXPECTED_WINDOWS[mouse])
    smallest = EXPECTED_WINDOWS[smallest_mouse]
    omitted = sorted({L for L in bbf.DOCUMENT_LENGTHS + bbf.HYBRID_LENGTHS if L >= smallest})
    bbf.DOCUMENT_LENGTHS = tuple(L for L in bbf.DOCUMENT_LENGTHS if L < smallest)
    bbf.HYBRID_LENGTHS = tuple(L for L in bbf.HYBRID_LENGTHS if L < smallest)
    if max(bbf.DEFAULT_PRIMARY_LENGTH, bbf.EQUIVALENCE_BLOCK_LENGTH) >= smallest:
        raise ValueError(f"{smallest_mouse} has too few sessions for the primary/TOST block lengths")
    if not omitted:
        return
    note = (f"Moving-block length L (L = {', '.join(map(str, omitted))} omitted: "
            f"{smallest_mouse} has only {smallest} test sessions)")

    def with_note(panel):
        def wrapped(ax, *args, **kwargs):
            output = panel(ax, *args, **kwargs)
            ax.set_xlabel(note, fontsize=ax.xaxis.label.get_fontsize())
            # fewer L values: keep the end annotations clear of the y tick labels
            low, high = ax.get_xlim()
            ax.set_xlim(low - 0.35, high + 0.35)
            return output
        return wrapped

    bbf._document_sensitivity_panel = with_note(bbf._document_sensitivity_panel)
    bbf._hybrid_sensitivity_panel = with_note(bbf._hybrid_sensitivity_panel)


def main() -> None:
    _limit_block_lengths(MICE)
    # Point the 20-model driver's globals (loader, layout fixes, grant page) at
    # the 22-model, 6-mouse registry.
    base.MODEL_SPECS = MODEL_SPECS
    base.MODEL_BY_ID = MODEL_BY_ID
    base.MODEL_ORDER = MODEL_ORDER
    base.MICE = MICE
    base.EXPECTED_WINDOWS = EXPECTED_WINDOWS
    base.MOUSE_STYLES = MOUSE_STYLES
    base.load_pooled_scores = load_pooled_scores
    base.LEFT_HEIGHT_RATIOS = LEFT_HEIGHT_RATIOS
    base.NEW_GROUP_COLOR[BIAS_GROUP] = BIAS_GROUP_COLOR   # grant-page class colour
    base.GRANT_GROUP_NAMES[BIAS_GROUP] = BIAS_GROUP_NAME  # grant-page class legend

    # fig25_pooled.generate writes fixed CSV names: let it write into a private
    # staging folder, then move the files under their new names.
    staging = OUTPUT_DIR / f".staging_{TAG}"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    fig25_pooled.OUTPUT_DIR = staging
    fig25_pooled.OUTPUT_NAME = MAIN_PDF
    import fig25_pooled_grant as grant
    grant.OUTPUT_DIR = OUTPUT_DIR
    grant.STEM = GRANT_STEM
    try:
        base.main()
        for path in staging.iterdir():
            target = OUTPUT_DIR / CSV_NAMES.get(path.name, path.name)
            if path.name not in CSV_NAMES and path.name != MAIN_PDF:
                raise RuntimeError(f"unexpected output {path.name}")
            path.replace(target)
            print(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


if __name__ == "__main__":
    main()
