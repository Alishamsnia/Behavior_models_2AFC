#!/usr/bin/env python3
"""Shared start pool for the Phonix cohort: every core always fits a start.

  python Phonix/tools/start_pool.py MOUSE KEY [KEY ...] --workers N [--window-set k/K]
         [--data-root DIR] [--results-root DIR] [--cache-dir DIR] [--plan-only]

The normal runner fits W windows x 8 starts and each window waits for its slowest
start, so finished cores sit idle. Here every (model, window, start) is one
single-core job in ONE pool of N workers: when a start finishes, that core takes
the next start of any window of any listed model. When a window's 8 starts exist,
a finalize job (queued first) runs the runner's own ``_fit_window`` on the cached
starts, which selects the winner and writes fit_result.json, starts/, predictions,
figures and the manifest exactly as the normal run does.

This reuses ``extra_tools/flat_start_pool.py`` (unchanged; verified bit-identical
for MC16/MC17) and only redirects it in memory to the Phonix configs, adapters and
results root. No src file, runner or existing config is touched, so the resume
fingerprints are unchanged.

Resume: rerun the same command. Complete windows are skipped by the runner's own
check, and finished starts are reused from --cache-dir/set_<k>of<K> when code, runner, registry,
raw data, window and optimizer settings all match (resubmit with the same --window-set). With --window-set, run
``run_model.py MOUSE KEY --finalize`` once after every window is complete
(global figures only).

Keys: wsls_history, action_history, dynamic, sensory_action, sensory_wsls,
sensory_dynamic (models 3-8). Models D, 1, 2 take minutes: use run_model.py.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import fcntl
import importlib
import multiprocessing
import os
from pathlib import Path
import sys
import types

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phonix_adapters  # noqa: E402,F401  (data adapters, here and in every spawned worker)
from phonix_adapters import PHONIX, REPO  # noqa: E402
from phonix_models import MICE, MODELS  # noqa: E402
import run_model  # noqa: E402
import flat_start_pool as fsp  # noqa: E402  (extra_tools, unchanged)

# key -> (fit module, single-start function, multistart function, start file pattern)
FAMILIES = {
    "wsls_history": ("extended_wsls_v1.fit", "fit_extended_wsls_single_initialization",
                     "fit_extended_wsls_all_initializations", "start_{:02d}/fit_result.json"),
    "action_history": ("extended_action_v1.fit", "fit_extended_action_single_initialization",
                       "fit_extended_action_all_initializations", "start_{:02d}/fit_result.json"),
    "dynamic": ("pure_dynamic_block_length_v1.fit", "fit_pure_dynamic_block_length_single_initialization",
                "fit_pure_dynamic_block_length_all_initializations", "start_{:02d}.json"),
    "sensory_action": fsp.FAMILIES["m1_action_kernel"],
    "sensory_wsls": fsp.FAMILIES["m1_stimulus_kernel"],
    "sensory_dynamic": fsp.FAMILIES["m2_dynamic"],
}
DEFAULT_DATA = "/home/ihsan/Desktop/data/Georgia_Tech/2AFC/Data/Behavior"
DEFAULT_RESULTS = PHONIX.parent / "results_sliding_window_phonix"

# ---- redirect flat_start_pool to Phonix (module import time: also runs in spawned workers)
fsp.FAMILIES = FAMILIES
fsp.adapter = types.SimpleNamespace(
    MODELS={k: (MODELS[k].stem, MODELS[k].runner, None, MODELS[k].workflow_flag, MODELS[k].kind)
            for k in FAMILIES},
    MICE=MICE)
_OPTS = {"data_root": os.environ.get("PHONIX_DATA_ROOT", DEFAULT_DATA),
         "results_root": Path(os.environ.get("PHONIX_RESULTS_ROOT", DEFAULT_RESULTS))}


def _runner_argv(mouse, key, output_dir=None, extra=()):
    ns = argparse.Namespace(data_root=_OPTS["data_root"], results_root=_OPTS["results_root"],
                            window_workers=1, start_workers=1, window_limit=None,
                            window_id=None, overwrite=False)
    return [MODELS[key].runner, *run_model.runner_argv(mouse, key, ns), *extra]


def _newest_input_mtime(key, registry_file):
    files = list((REPO / "src").rglob("*.py")) + list((PHONIX / "tools").glob("phonix_adapters.py"))
    files += [REPO / "scripts" / f"{MODELS[key].runner}.py", Path(registry_file),
              REPO / "extra_tools" / "run_mc16_mc17.py", REPO / "extra_tools" / "run_yh24lg_expanded.py"]
    return max(p.stat().st_mtime for p in files if p.exists())


fsp.runner_argv = _runner_argv
fsp._newest_input_mtime = _newest_input_mtime


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mouse", choices=MICE)
    ap.add_argument("keys", nargs="+", choices=sorted(FAMILIES))
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--window-set", help="fit only windows k, k+K, ... (k/K) of every listed model")
    ap.add_argument("--data-root", default=_OPTS["data_root"])
    ap.add_argument("--results-root", type=Path, default=_OPTS["results_root"])
    ap.add_argument("--cache-dir", type=Path, default=PHONIX / "pool_cache")
    ap.add_argument("--plan-only", action="store_true", help="report what would run, fit nothing")
    ap.add_argument("--window-limit", type=int, help="testing only")
    o = ap.parse_args()
    if not 1 <= o.workers <= multiprocessing.cpu_count():
        raise SystemExit("--workers must be between 1 and the CPU count")
    # workers inherit these through the environment (spawn re-imports this file)
    os.environ["PHONIX_DATA_ROOT"] = _OPTS["data_root"] = str(o.data_root)
    os.environ["PHONIX_RESULTS_ROOT"] = str(o.results_root)
    _OPTS["results_root"] = o.results_root.resolve()

    # never run the same mouse x model x window set twice on this machine
    wset = (o.window_set or "all").replace("/", "of")
    tag = f"{o.mouse}_{'+'.join(o.keys)}_{wset}"
    # one cache per window set: concurrent split jobs must not share context.pkl
    cache_root = (o.cache_dir / f"set_{wset}").resolve()
    lock_dir = o.cache_dir / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    locks = []
    for key in o.keys:
        handle = open(lock_dir / f"{o.mouse}_{key}_{wset}.lock", "w")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"{o.mouse} {key} set {wset} is already running in another pool here")
        locks.append(handle)

    from _resume_staleness import source_code_sha256
    source_sha = source_code_sha256(REPO / "src")
    extra = ("--window-limit", str(o.window_limit)) if o.window_limit else ()
    plans = []
    for key in o.keys:
        runner = importlib.import_module(MODELS[key].runner)
        saved = runner.build_sliding_windows, getattr(runner, "_generate_sliding_global_figures", None)
        if o.window_set:
            run_model.install_window_subset(runner, o.window_set)
        try:
            plans.append(fsp.plan_model(o.mouse, key, source_sha, cache_root, str(_OPTS["results_root"]), extra))
        finally:
            runner.build_sliding_windows = saved[0]
    if o.plan_only:
        return 0

    # interleave models window by window; finalize jobs jump the queue
    queue, remaining, items, rank = deque(), {}, {}, 0
    while True:
        added = False
        for plan in plans:
            if rank < len(plan["windows"]):
                item = plan["windows"][rank]
                ident = (plan["key"], item["window_id"])
                items[ident] = dict(item, context_path=plan["context_path"])
                remaining[ident] = len(item["todo"])
                for sid, meta in item["todo"]:
                    queue.append((ident, sid, ("start", plan["key"], item["data_path"], sid,
                                               item["start_paths"][sid], meta)))
                added = True
        if not added:
            break
        rank += 1
    for ident, count in remaining.items():
        if count == 0:
            queue.appendleft(fsp._finalize_job(ident, items[ident]))
    total = sum(1 for job in queue if job[2][0] == "start")
    fsp.log(f"pool {tag}: {o.workers} workers, {total} starts, {len(items)} windows to finalize")
    failures = starts = windows = 0
    pending: dict = {}
    with ProcessPoolExecutor(o.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=fsp._worker_init) as pool:
        while queue or pending:
            while queue and len(pending) < o.workers:
                ident, sid, job = queue.popleft()
                fn = fsp.compute_start if job[0] == "start" else fsp.finalize_window
                pending[pool.submit(fn, *job[1:])] = (ident, sid, job[0])
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                ident, sid, kind = pending.pop(future)
                try:
                    result = future.result()
                except Exception as error:  # noqa: BLE001
                    failures += 1
                    fsp.log(f"FAIL {ident[0]} w{ident[1]:03d} {kind} {sid}: {type(error).__name__}: {error}")
                    remaining[ident] = -10**6
                    continue
                if kind == "start":
                    starts += 1
                    fsp.log(f"start  {ident[0]} w{ident[1]:03d} s{sid:02d} {result[3] / 3600:.2f}h [{starts}/{total}]")
                    remaining[ident] -= 1
                    if remaining[ident] == 0:
                        queue.appendleft(fsp._finalize_job(ident, items[ident]))
                else:
                    windows += 1
                    fsp.log(f"WINDOW {ident[0]} w{ident[1]:03d} complete winner={result[2]} [{windows}/{len(items)}]")
    fsp.log(f"finished {tag}: {windows}/{len(items)} windows, {failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
