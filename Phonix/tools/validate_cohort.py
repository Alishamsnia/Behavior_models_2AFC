#!/usr/bin/env python3
"""Validate the Phonix cohort without fitting anything (new file only).

For each mouse:
1. every registry of the 17 models loads with its own, unchanged loader, inside
   a freshly *spawned* process (as cluster workers are), so checksums, the
   ``extends`` chains and the adapters are all exercised;
2. the M0 donor registry is used to prepare the sliding data from the raw files;
   the windows' sessions must equal the Phonix split, i.e. the complete-session
   list, in order;
3. every registry that carries its own split (M0, M2-static) points to the same
   Phonix split file.

  python Phonix/tools/validate_cohort.py MC06 [MC07 ...] [--data-root DIR] [--skip-data]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib
import json
import multiprocessing
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phonix_adapters  # noqa: E402,F401
from phonix_adapters import PHONIX  # noqa: E402
from phonix_models import MICE, MODELS, RAW_DIR  # noqa: E402
from run_model import COHORT_SPLIT, registry_path  # noqa: E402


def _loader(module):
    if hasattr(module, "kappa_fixed"):  # run_m0_sensory_kappa_fixed_1_sliding_window
        return module.kappa_fixed.load_m0_kappa_fixed_registry
    if hasattr(module, "load_registry"):
        return module.load_registry
    names = [n for n in dir(module) if n.startswith("load_") and n.endswith("registry")]
    if "load_model_registry" in names:
        return module.load_model_registry
    if len(names) != 1:
        raise RuntimeError(f"{module.__name__}: cannot pick a registry loader from {names}")
    return getattr(module, names[0])


def load_all(mouse: str) -> list[str]:
    out = []
    for key, m in MODELS.items():
        module = importlib.import_module(m.runner)
        reg = _loader(module)(registry_path(mouse, key))
        model_id = getattr(reg, "model_id", None)
        if model_id is not None and model_id != m.model_id:
            raise RuntimeError(f"{mouse} {key}: registry model_id {model_id} != {m.model_id}")
        n = len(getattr(reg, "initializations", ()) or ())
        out.append(f"{m.number or '-':>2} {key:<20} {m.model_id:<55} starts={n}")
    return out


def check_mouse(mouse: str, data_root: Path, skip_data: bool) -> None:
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(1, mp_context=ctx) as pool:
        lines = pool.submit(load_all, mouse).result()
    print(f"== {mouse}: {len(lines)} registries load in a spawned worker", flush=True)
    for line in lines:
        print("   " + line, flush=True)
    split_name = COHORT_SPLIT.format(low=mouse.lower()) + ".csv"
    for stem in ("m0_sensory_v1", "m2_hmm_static_v1"):
        cfg = json.loads((PHONIX / "config" / f"{stem}_{mouse.lower()}.json").read_text())
        if Path(cfg["split"]["assignment_file"]).name != split_name:
            raise RuntimeError(f"{mouse} {stem}: split {cfg['split']['assignment_file']} != {split_name}")
    if skip_data:
        return
    import pandas as pd
    import run_m0_sliding_window as runner
    from m0_sensory_v1.registry import load_model_registry
    reg = load_model_registry(registry_path(mouse, "sensory_donor"))
    prepared = runner.prepare_sliding_data(data_root / RAW_DIR[mouse], reg)
    split = pd.read_csv(PHONIX / "config" / "splits" / split_name)
    manifest = json.loads((PHONIX / "config" / "subjects" /
                           f"{mouse.lower()}_complete_sessions_20261222.json").read_text())
    if list(split["session_id"]) != manifest["session_ids"]:
        raise RuntimeError(f"{mouse}: split sessions differ from the complete-session list")
    from m0_sliding_window_v1 import build_sliding_windows
    if list(prepared.assignments["session_id"]) != manifest["session_ids"]:
        raise RuntimeError(f"{mouse}: prepared assignments differ from the complete-session list")
    if set(prepared.partitions) != set(manifest["session_ids"]):
        raise RuntimeError(f"{mouse}: block partitions do not cover exactly the listed sessions")
    windows = build_sliding_windows(prepared.assignments)
    used = sorted({s for w in windows for s in (*w.training_session_ids, *w.validation_session_ids,
                                                w.test_session_id)})
    if used != sorted(manifest["session_ids"]):
        raise RuntimeError(f"{mouse}: windows do not use exactly the complete-session list")
    if [w.test_session_id for w in windows] != manifest["session_ids"][12:]:
        raise RuntimeError(f"{mouse}: test sessions are not sessions 13..N in order")
    print(f"   data: {len(windows)} windows, sessions 1..{len(manifest['session_ids'])} used, "
          f"tests = sessions 13..{len(manifest['session_ids'])}  OK", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mice", nargs="+", choices=MICE)
    ap.add_argument("--data-root", type=Path,
                    default=Path("/home/ihsan/Desktop/data/Georgia_Tech/2AFC/Data/Behavior"))
    ap.add_argument("--skip-data", action="store_true")
    a = ap.parse_args()
    for mouse in a.mice:
        check_mouse(mouse, a.data_root, a.skip_data)
    print("ALL OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
