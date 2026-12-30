#!/usr/bin/env python3
"""Pooled Figure 25 for 22 models x 4 mice (MC06, MC07, MC08, YH24LG; 128
held-out sessions).

Identical to extra_tools/fig25_pooled_20models.py (pages, statistics, layout
fixes, overlap checks) with two more models added to the registry:

* m0_sensory_kappa_fixed_1 (M0_sensory_v1_kappa_fixed_1): M0 with kappa = 1,
  placed in the "Sensory only" group next to m0_sensory;
* extended_wsls_two_rates (Extended_WSLS_two_rates_v1): WSLS history kernel
  with separate win / loss learning rates, placed in the WSLS group next to
  extended_wsls.

Outputs replace the fig25 files in pooled/model_comparison/ (same names); the
previous 20-model files were copied to pooled/model_comparison_20models_backup/
on 2026-12-03. No model is retrained.

  python extra_tools/fig25_pooled_22models.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT / "extra_tools"))

from post_analysis.expanded_model_comparison.config import GROUP_COLOR, ExpandedModelSpec  # noqa: E402
import fig25_pooled  # noqa: E402
import fig25_pooled_20models as base  # noqa: E402

OUTPUT_DIR = fig25_pooled.OUTPUT_DIR  # pooled/model_comparison, same file names as before

KAPPA_FIXED = ExpandedModelSpec(
    "m0_sensory_kappa_fixed_1", "M0_sensory_v1_kappa_fixed_1", "sensory_kappaFixed1_lapse",
    "sensory_kappaFixed1_lapse", "M0", "m0", ("w", "s0", "ell_short", "ell_long"), GROUP_COLOR["m0"],
)
WSLS_TWO_RATES = ExpandedModelSpec(
    "extended_wsls_two_rates", "Extended_WSLS_two_rates_v1", "wslsHistory_winLossRates_lapse",
    "wslsHistory_winLossRates_lapse", "WSLS", "wsls", ("ell_short", "ell_long", "a_win", "a_loss"),
    GROUP_COLOR["wsls"],
)


def _with_insertions(specs):
    out = []
    for spec in specs:
        out.append(spec)
        if spec.model_id == "extended_wsls":
            out.append(WSLS_TWO_RATES)
        elif spec.model_id == "m0_sensory":
            out.append(KAPPA_FIXED)
    return tuple(out)


MODEL_SPECS = _with_insertions(base.MODEL_SPECS)
MODEL_BY_ID = {spec.model_id: spec for spec in MODEL_SPECS}
MODEL_ORDER = tuple(spec.model_id for spec in MODEL_SPECS)
if len(MODEL_ORDER) != 22 or len(set(MODEL_ORDER)) != 22:
    raise RuntimeError("expected 22 distinct models")


def main() -> None:
    # Point the 20-model driver's module globals (used by its loader, layout
    # fixes and grant page) at the 22-model registry, and redirect outputs.
    base.MODEL_SPECS = MODEL_SPECS
    base.MODEL_BY_ID = MODEL_BY_ID
    base.MODEL_ORDER = MODEL_ORDER
    # taller ranking panel A so 22 two-line labels fit
    base.LEFT_HEIGHT_RATIOS = (2.1, 0.55, 0.36, 0.55)
    fig25_pooled.OUTPUT_DIR = OUTPUT_DIR
    import fig25_pooled_grant as grant
    grant.OUTPUT_DIR = OUTPUT_DIR
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    base.main()


if __name__ == "__main__":
    main()
