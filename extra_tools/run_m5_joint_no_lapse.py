#!/usr/bin/env python3
"""Dispatch one lapse-removed M5 variant for one mouse to the sliding-window runner.

  python extra_tools/run_m5_joint_no_lapse.py MOUSE VARIANT [runner arguments]
  python extra_tools/run_m5_joint_no_lapse.py MOUSE VARIANT check

MOUSE: MC06 MC07 MC08 MC16 MC17 YH24LG.  VARIANT: none | no_short | no_long.
The existing data adapters are imported (never edited): run_mc16_mc17 for
MC16/MC17 (202606 file layout) and run_yh24lg_m0 for YH24LG (filenames).
"""
from __future__ import annotations

from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
for _d in (REPO / "isolated_models", REPO / "scripts", REPO / "src", REPO / "extra_tools"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

DATA = Path("/home/ihsan/Desktop/data/Georgia_Tech/2AFC/Data/Behavior")
RAW = {"MC06": "SCHR_MC06", "MC07": "SCHR_MC07", "MC08": "SCHR_MC08",
       "YH24LG": "YH24LG", "MC16": "MC16_SChR", "MC17": "MC17_SChR"}
SUFFIX = {"MC06": "_mc06", "MC07": "_mc07", "MC08": "", "YH24LG": "_yh24lg",
          "MC16": "_mc16", "MC17": "_mc17"}
TAG = {"none": "_no_lapse", "no_short": "_no_short_lapse", "no_long": "_no_long_lapse"}


def registry_path(mouse, variant):
    return (REPO / "isolated_models/config/m5_joint_no_lapse_v1" /
            f"m5_joint_dynamic_wslsHist_action_hist{TAG[variant]}_v1{SUFFIX[mouse]}.json")


def install_adapter(mouse):
    if mouse in {"MC16", "MC17"}:
        import run_mc16_mc17  # noqa: F401  (patches data preparation at import)
    elif mouse == "YH24LG":
        import run_yh24lg_m0  # noqa: F401  (patches filename parsing at import)


def main(argv):
    if len(argv) < 2 or argv[0] not in RAW or argv[1] not in TAG:
        raise SystemExit(__doc__)
    mouse, variant, rest = argv[0], argv[1], argv[2:]
    install_adapter(mouse)
    if rest == ["check"]:
        from m5_joint_no_lapse_v1.parameters import free_parameter_order
        from m5_joint_no_lapse_v1.registry import load_registry
        registry = load_registry(registry_path(mouse, variant))
        print(mouse, variant, registry.model_id, "base:", registry.base.config_path.name,
              "free parameters:", len(free_parameter_order(variant)))
        return 0
    import run_m5_joint_no_lapse_sliding_window as runner
    return runner.main(["--raw-data-root", str(DATA / RAW[mouse]),
                        "--registry", str(registry_path(mouse, variant)), *rest])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
