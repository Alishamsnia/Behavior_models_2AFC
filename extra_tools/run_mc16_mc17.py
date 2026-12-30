#!/usr/bin/env python3
"""MC16/MC17 data adapter, config preparation and dispatch for the 20 models.

New file only: no src file, runner, or existing config is edited. Everything is
installed at import time, so spawned window/start workers inherit it.

Adapted in memory, and only for files named MC16_*/MC17_*:
* filenames (no SChR token; version "202606");
* the 202606 file layout, following Behavior/New_version/Module/Trial_properties.py:
  Outcomes 1/2/3/4 -> Reward (RewardNaive)/Punish/DidNotChoose/ChangingMindReward,
  BlockTypes 1/2/3 -> 0/1/2 (neutral/short/long), duration = saved ISI,
  no naive warm-up count in the GUI -> warm_up = 0;
* the 5+5 discrete-ISI inclusion filter is bypassed (continuous ISIs), so for
  these mice the audit column passes_legacy_isi_filter only means "bypassed".
Optogenetics is not touched or used: opto trials are ordinary trials.

  python extra_tools/run_mc16_mc17.py MC16 prepare
  python extra_tools/run_mc16_mc17.py MC16 check [model]
  python extra_tools/run_mc16_mc17.py MC16 <model> [runner arguments]
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from hashlib import sha256
import importlib
import json
import math
import multiprocessing
from pathlib import Path
import re
import sys

REPO = Path(__file__).resolve().parents[1]
for _d in (REPO / "extra_tools", REPO / "src", REPO / "scripts"):
    sys.path.insert(0, str(_d))

import numpy as np  # noqa: E402
from m0_sensory_v1.data import preparation  # noqa: E402

DATA = Path("/home/ihsan/Desktop/data/Georgia_Tech/2AFC/Data/Behavior")
MICE = ("MC16", "MC17")
_PATTERN = re.compile(
    r"^(MC16|MC17)_block_single_interval_discrimination_(V_\d+|202606)_(\d{8}_\d{6})$")
_parse0 = preparation.parse_behavior_file_path
_load0 = preparation.load_session_mat
_bins0 = preparation.has_required_isi_bins


def _parse(path):
    m = _PATTERN.fullmatch(Path(path).stem)
    if m is None:
        return _parse0(path)
    return preparation.SessionFileMetadata(
        mouse_id=m[1], session_id=Path(path).stem, task_version=m[2],
        session_date=datetime.strptime(m[3], "%Y%m%d_%H%M%S"))


def _onset(states, *names):
    for name in names:
        value = np.ravel(np.asarray(states.get(name, np.nan), dtype=float))
        if value.size and math.isfinite(value[0]):
            return float(value[0])
    return None


def _outcome(code, states):
    if code == 1:
        naive = _onset(states, "NaiveReward", "NaiveRewardDeliver")
        if naive is not None:
            return "RewardNaive", naive
        return "Reward", _onset(states, "Reward", "PreOutcomeDelay", "PreRewardDelay")
    if code == 2:
        return "Punish", _onset(states, "ServoOutPunish", "Punish", "PunishITI")
    if code == 3:
        return "DidNotChoose", _onset(states, "ServoOutPunish", "DidNotChoose", "ChoiceWindow")
    if code == 4:
        return "ChangingMindReward", _onset(states, "Reward", "ChangeMindWindow")
    raise ValueError(f"unknown 202606 outcome code {code}")


def convert_202606(s, name):
    n = int(s["nTrials"])
    cols = {k: list(np.ravel(s[k])) for k in ("Outcomes", "BlockTypes", "TrialTypes", "ISI", "Contingency")}
    if any(len(v) < n for v in cols.values()) or len(s["RawEvents"]["Trial"]) < n:
        raise ValueError(f"{name}: per-trial fields shorter than nTrials={n}")
    if {int(c) for c in cols["Contingency"][:n]} != {1} or int(s["TrialSettings"][0]["GUI"]["Contingency"]) != 1:
        raise ValueError(f"{name}: adapter was verified for normal contingency only")
    trials = []
    for i in range(n):
        label, time = _outcome(int(cols["Outcomes"][i]), s["RawEvents"]["Trial"][i]["States"])
        if time is None:
            raise ValueError(f"{name}: trial {i + 1} outcome {label} has no onset time")
        trials.append({"States": {label: time}, "Events": {}})
    out = dict(s)
    out["RawEvents"] = {"Trial": trials}
    out["BlockTypes"] = [{1: 0, 2: 1, 3: 2}[int(b)] for b in cols["BlockTypes"][:n]]
    out["TrialTypes"] = cols["TrialTypes"][:n]
    out["ProcessedSessionData"] = [{"trial_isi": {"PostMeanISI": float(x)}} for x in cols["ISI"][:n]]
    return out


def _load(path):
    s = _load0(path)
    if _PATTERN.fullmatch(Path(path).stem) and "Outcomes" in s:
        return convert_202606(s, Path(path).stem)
    return s


def _bins(model_trials, **kw):
    passes, short, long_ = _bins0(model_trials, **kw)
    if len(model_trials) and model_trials["mouse_id"].isin(MICE).all():
        passes = True
    return passes, short, long_


preparation.parse_behavior_file_path = _parse
preparation.load_session_mat = _load
preparation.has_required_isi_bins = _bins

from run_yh24lg_expanded import MODELS as _EXPANDED  # noqa: E402  (its adapter falls through to ours)

# key -> (config stem, runner module, registry loader, has --workflow, kind)
MODELS = {"sensory": ("m0_sensory_v1", "run_m0_sliding_window", None, True, "m0")}
for _key in ("pure_wsls", "pure_action", "extended_wsls", "extended_action", "pure_static",
             "pure_dynamic", "m1_previous_wsls_bias", "m1_previous_action_bias",
             "m1_stimulus_kernel", "m1_action_kernel", "m2_static", "m2_dynamic",
             "m2_previous_wsls_bias", "m2_previous_action_bias"):
    MODELS[_key] = (*_EXPANDED[_key], "std")
for _key, _stem in (("m5_pure_joint", "m5_pure_joint_dynamic_wslsHist_action_hist"),
                    ("m5_joint_all", "m5_joint_dynamic_wslsHist_action_hist"),
                    ("m5_joint_wsls_action", "m5_joint_wslsHist_action_hist"),
                    ("m5_joint_dynamic_action", "m5_joint_dynamic_action_hist"),
                    ("m5_joint_dynamic_wsls", "m5_joint_dynamic_wslsHist")):
    MODELS[_key] = (f"{_stem}_v1", f"run_{_stem}_sliding_window", "load_registry", False, "m5")
MODELS["m5_joint_all_kappa_fixed_1"] = (
    "m5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1_v1",
    "run_m5_joint_dynamic_wslsHist_action_hist_sliding_window", "load_registry", False, "m5",
)


def registry_path(mouse, stem):
    return REPO / f"config/{stem}_{mouse.lower()}.json"


def raw_root(mouse):
    return DATA / f"{mouse}_SChR"


def session_manifest(mouse):
    return REPO / f"config/subjects/{mouse.lower()}_model_v24_commented_sessions.json"


def _dump(obj):
    return json.dumps(obj, indent=2) + "\n"


def prepare(mouse):
    from m0_sensory_v1.data.splits import create_chronological_splits
    from m0_sensory_v1.data.task_moments import estimate_task_moments
    from m0_sliding_window_v1 import build_sliding_windows
    from m0_sliding_window_v1.experiment import partition_final_two_blocks

    low = mouse.lower()
    ids = json.loads(session_manifest(mouse).read_text())["session_ids"]
    if len(ids) != len(set(ids)):
        raise RuntimeError("duplicate sessions in manifest")
    paths = [raw_root(mouse) / f"{i}.mat" for i in ids]
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(p)
    print(f"{mouse}: auditing {len(ids)} sessions (no fitting).", flush=True)
    data = preparation.prepare_dataset(paths, require_legacy_isi_bins=True)
    c = data.canonical_trials
    if list(data.sessions["session_id"]) != ids:
        raise RuntimeError("manifest is not chronological")
    if not c["mouse_id"].eq(mouse).all() or not c["contingency_index"].eq(1).all():
        raise RuntimeError("unexpected mouse or contingency")
    if c[["duration_s", "category_long", "true_block"]].isna().any().any():
        raise RuntimeError("missing duration, category or block")
    if c.loc[c.category_long.eq(0), "duration_s"].max() >= c.loc[c.category_long.eq(1), "duration_s"].min():
        print("WARNING: short and long duration ranges overlap", flush=True)
    for _, frame in c.groupby("session_id", sort=False):
        partition_final_two_blocks(frame)
    for block, (lo, hi) in {"N": (.40, .60), "S": (.1, .35), "L": (.65, .9)}.items():
        p = float(c.loc[c.true_block.eq(block), "category_long"].astype(float).mean())
        print(f"  block {block}: P(long)={p:.3f}", flush=True)
        if not lo < p < hi:
            raise RuntimeError(f"block {block} code mapping is inconsistent: P(long)={p:.3f}")
    version = f"chronological_70_15_15_{low}_v1"
    assign = create_chronological_splits(data.sessions, split_version=version)
    assign["session_date"] = assign["session_date"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    csv = assign.to_csv(index=False, lineterminator="\n")
    digest = sha256(csv.encode()).hexdigest()
    split = REPO / f"config/splits/{version}.csv"
    windows = build_sliding_windows(assign)
    moments = estimate_task_moments(
        c, source=f"All presented category/duration pairs from the {len(ids)} listed {mouse} sessions").as_dict()
    m0 = json.loads((REPO / "config/m0_sensory_v1_mc07.json").read_text())
    m0["subject_id"] = mouse
    m0["session_source_manifest"] = str(session_manifest(mouse).relative_to(REPO))
    m0["task_moments"] = moments
    m0["split"].update(version=version, assignment_file=str(split.relative_to(REPO)), assignment_sha256=digest)
    counts = assign["split_role"].value_counts().to_dict()
    files = {split: csv, split.with_suffix(".json"): _dump({
        "split_version": version, "policy": "chronological_per_mouse_largest_remainder",
        "proportions": m0["split"]["proportions"], "tie_priority": m0["split"]["tie_priority"],
        "assignment_file": split.name, "assignment_sha256": digest,
        "source": f"{len(ids)} listed {mouse} sessions; legacy 5+5 ISI filter bypassed; opto trials kept",
        "source_session_manifest": f"../subjects/{session_manifest(mouse).name}",
        "excluded_before_split": [], "counts_by_mouse": {mouse: {"total": len(assign), **counts}},
        "locked_test_evaluated": False})}
    content = {"m0_sensory_v1": _dump(m0)}

    def build(stem):
        """Same content as the YH24LG config, with this mouse's split, moments and hashes."""
        if stem in content:
            return content[stem]
        cfg = json.loads((REPO / f"config/{stem}_yh24lg.json").read_text())
        for value in cfg.values():
            if isinstance(value, dict) and set(value) == {"file", "sha256"}:
                src = Path(value["file"]).name.removesuffix("_yh24lg.json")
                value["file"] = f"config/{src}_{low}.json"
                value["sha256"] = sha256(build(src).encode()).hexdigest()
        if "source_registries" in cfg:
            cfg["source_registries"] = {k: v.replace("_yh24lg", f"_{low}") for k, v in cfg["source_registries"].items()}
        if "task_moments" in cfg:
            cfg["task_moments"] = moments
            cfg["split"].update(version=version, assignment_file=str(split.relative_to(REPO)))
        content[stem] = _dump(cfg)
        return content[stem]

    for stem, *_ in MODELS.values():
        build(stem)
    for stem, text in content.items():
        if "yh24lg" in text.lower():
            raise RuntimeError(f"YH24LG reference left in {stem}")
        files[registry_path(mouse, stem)] = text
    for p, text in files.items():
        if p.exists() and p.read_text() != text:
            raise RuntimeError(f"Existing frozen artifact differs; refusing to overwrite: {p}")
    for p, text in files.items():
        if not p.exists():
            with p.open("x", encoding="utf-8") as h:
                h.write(text)
    print(f"{mouse} ready: {len(ids)} sessions, {len(c)} trials, "
          f"{len(data.model_trials)} valid choices, {len(windows)} windows", flush=True)
    print("  moments:", moments, flush=True)


def window_count(mouse):
    with (REPO / f"config/splits/chronological_70_15_15_{mouse.lower()}_v1.csv").open() as h:
        return sum(1 for _ in h) - 1 - 12


def check(mouse, keys, depth=2):
    """Load registries and parse/convert one 202606 file through two spawn levels."""
    if depth:
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
            return pool.submit(check, mouse, keys, depth - 1).result()
    sid = json.loads(session_manifest(mouse).read_text())["session_ids"][-1]
    data = preparation.prepare_dataset([raw_root(mouse) / f"{sid}.mat"], require_legacy_isi_bins=True)
    if not data.sessions["included_in_model_trials"].all() or not data.canonical_trials["outcome"].eq("Punish").any():
        raise RuntimeError("adapter did not reach the spawned worker")
    for key in keys:
        stem, module_name, loader, _, kind = MODELS[key]
        module = importlib.import_module(module_name)
        if kind == "m0":
            from m0_sensory_v1.registry import load_model_registry as load
        else:
            load = getattr(module, loader)
        reg = load(registry_path(mouse, stem))
        if kind != "m5" and len(reg.initializations) != 8:
            raise RuntimeError(f"{key}: expected eight starts")
    return list(keys)


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in MICE:
        raise SystemExit("Usage: run_mc16_mc17.py MC16|MC17 prepare|check|windows|" + "|".join(MODELS))
    _mouse, _cmd = sys.argv[1], sys.argv[2]
    if _cmd == "prepare":
        prepare(_mouse)
    elif _cmd == "windows":
        print(window_count(_mouse))
    elif _cmd == "check":
        print(_mouse, "validated:", ", ".join(check(_mouse, sys.argv[3:] or list(MODELS))))
    elif _cmd in MODELS:
        stem, module_name, *_ = MODELS[_cmd]
        sys.argv = [module_name, "--raw-data-root", str(raw_root(_mouse)),
                    "--registry", str(registry_path(_mouse, stem).relative_to(REPO)), *sys.argv[3:]]
        raise SystemExit(importlib.import_module(module_name).main())
    else:
        raise SystemExit("Unknown command or model: " + _cmd)
