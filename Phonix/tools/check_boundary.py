"""Check the short/long labels against the category boundary (read-only).

Rule (user, 2026-12-22): duration < boundary -> short, otherwise long; the boundary is
1.25 s for some sessions and 1.5 s for others. For every listed session this finds which
boundary its presented durations imply and counts trials whose `category_long` disagrees.
Writes Phonix/logs/boundary_check.csv. Usage: python Phonix/tools/check_boundary.py [MICE...]
"""
from __future__ import annotations

import json
import sys

import phonix_adapters  # noqa: F401  (installs MC15/MC16/MC17/YH24LG adapters)
from phonix_adapters import PHONIX, REPO
from phonix_models import MICE, RAW_DIR

import pandas as pd
from pathlib import Path
from m0_sensory_v1.data import preparation

DATA_ROOT = Path("/home/ihsan/Desktop/data/Georgia_Tech/2AFC/Data/Behavior")
BOUNDARIES = (1.25, 1.5)


def main(mice):
    rows = []
    for mouse in mice:
        ids = json.loads((REPO / f"config/subjects/{mouse.lower()}_complete_sessions_20261222.json").read_text())["session_ids"]
        paths = [DATA_ROOT / RAW_DIR[mouse] / f"{i}.mat" for i in ids]
        c = preparation.prepare_dataset(paths, require_legacy_isi_bins=True).canonical_trials
        for sid, f in c.groupby("session_id", sort=False):
            d, lab = f["duration_s"].astype(float), f["category_long"].astype(int)
            mx_s, mn_l = d[lab.eq(0)].max(), d[lab.eq(1)].min()
            fits = [b for b in BOUNDARIES if mx_s < b <= mn_l]
            mism = {b: int(((d >= b).astype(int) != lab).sum()) for b in BOUNDARIES}
            rows.append(dict(mouse=mouse, session_id=sid, n=len(f), max_short=round(mx_s, 4), min_long=round(mn_l, 4),
                             boundaries_consistent="|".join(map(str, fits)) or "NONE",
                             mismatch_1p25=mism[1.25], mismatch_1p5=mism[1.5]))
        t = pd.DataFrame([r for r in rows if r["mouse"] == mouse])
        print(mouse, len(t), "sessions |", t["boundaries_consistent"].value_counts().to_dict(),
              "| sessions with no valid boundary:", int(t["boundaries_consistent"].eq("NONE").sum()), flush=True)
    out = PHONIX / "logs/boundary_check.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1:] or list(MICE))
