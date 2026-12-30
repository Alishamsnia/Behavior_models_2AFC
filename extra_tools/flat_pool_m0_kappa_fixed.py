#!/usr/bin/env python3
"""One pool of single-core start fits for M0_sensory_v1_kappa_fixed_1, all mice.

    python extra_tools/flat_pool_m0_kappa_fixed.py --workers 36 MC06 MC07 MC08 MC16 MC17 YH24LG

Every (mouse, window, start) is one single-threaded job in ONE pool of
--workers processes. A core that finishes a start takes the next start of any
window of any mouse, so no core waits for a slow start. When a window's eight
starts exist, a "finalize" job (queued ahead of the remaining starts) runs M0's
own ``_fit_window`` on the cached starts. That job picks the winner and writes
fit_result.json, starts/, predictions, figures and the manifest exactly as the
normal run does.

Each start is computed with the same call M0's sequential multistart makes
(``fit_single_initialization_with_strategy`` with the registered settings).
The per-start seed is set inside that function, so results do not depend on
which worker runs a start.

Resume: complete windows are skipped by the runner's own check. Finished
starts are cached in logs/flat_pool_m0_kappa_fixed/ and reused only if the
code fingerprint, registry, starts, split, raw data and optimizer settings all
match. Rerun the same command after a stop.
"""
from __future__ import annotations

import argparse
import inspect
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime
from hashlib import sha256
import multiprocessing
import os
from pathlib import Path
import pickle
import sys
import time

REPO = Path(__file__).resolve().parents[1]
for _d in (REPO / "scripts", REPO / "extra_tools", REPO / "model_extensions", REPO / "src"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

# Installs the objective hook, fixed-kappa loader/fingerprint and data adapters
# here and in every spawned worker (this file is the workers' __mp_main__).
import run_m0_sensory_kappa_fixed_1_sliding_window as kfrun  # noqa: E402
from m0_sensory_v1.model import fit as m0_fit  # noqa: E402

runner = kfrun.runner
MODEL_ID = kfrun.kappa_fixed.MODEL_ID
DATA = Path("/home/ihsan/Desktop/data/Georgia_Tech/2AFC/Data/Behavior")
MICE = {  # mouse -> (registry suffix, raw data folder)
    "MC06": ("_mc06", DATA / "SCHR_MC06"),
    "MC07": ("_mc07", DATA / "SCHR_MC07"),
    "MC08": ("", DATA / "SCHR_MC08"),
    "MC16": ("_mc16", DATA / "MC16_SChR"),
    "MC17": ("_mc17", DATA / "MC17_SChR"),
    "YH24LG": ("_yh24lg", DATA / "YH24LG"),
}
CACHE = REPO / "logs" / "flat_pool_m0_kappa_fixed"
START_KWARGS = ("optimizer_strategy", "max_epochs_override", "initial_learning_rate_override",
                "adam_warmup_epochs", "lbfgs_settings", "allow_short_convergence_budget")


def log(message: str) -> None:
    print(f"{datetime.now():%F %T} {message}", flush=True)


def _atomic_pickle(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    with tmp.open("wb") as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def runner_argv(mouse: str, output_dir: str, extra: tuple[str, ...] = ()) -> list[str]:
    """The launcher's arguments, with one start process per window (the pool
    supplies the parallelism)."""
    suffix, raw = MICE[mouse]
    return ["run_m0_sliding_window", "--raw-data-root", str(raw),
            "--registry", f"config/m0_sensory_v1_kappa_fixed_1{suffix}.json",
            "--workflow", "full_session_matched",
            "--sliding-output-dir", output_dir, "--single-output-dir", "results_single_session",
            "--window-parallel-workers", "1", "--parallel-workers", "1",
            "--cpu-threads-per-worker", "1", "--optimizer", "lbfgs", "--resume", "--sliding-only",
            *extra]


# --------------------------------------------------------------------------- worker side
_CACHE: dict[str, object] = {}


def _worker_init() -> None:
    try:  # die with the parent instead of fitting on as an orphan
        import ctypes
        import signal
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)
    except Exception:  # noqa: BLE001
        pass
    import torch
    torch.set_num_threads(1)


def _load(path: str):
    if path not in _CACHE:
        if len(_CACHE) > 8:
            _CACHE.clear()
        with open(path, "rb") as handle:
            _CACHE[path] = pickle.load(handle)
    return _CACHE[path]


def compute_start(data_path: str, start_id: int, out_path: str, meta: dict) -> tuple:
    """Fit one registered start exactly as M0's sequential multistart does."""
    started = time.monotonic()
    train, validation, registry, kwargs = _load(data_path)
    if not kfrun.kappa_fixed.objective_hook_installed():
        raise RuntimeError("objective hook missing in worker")
    initialization = next(i for i in registry.initializations if i.start_id == start_id)
    run = m0_fit.fit_single_initialization_with_strategy(
        train, validation, registry, initialization,
        **{name: kwargs[name] for name in START_KWARGS})
    if run.best_raw_parameters[4] != 0.0 or run.best_constrained_parameters[4] != 1.0:
        raise RuntimeError(f"start {start_id}: kappa moved")
    _atomic_pickle({"meta": meta, "run": run}, Path(out_path))
    return start_id, time.monotonic() - started


def finalize_window(context_path: str, window_id: int, start_paths: dict[int, str]) -> tuple:
    """Run M0's own _fit_window, serving the eight cached starts."""
    started = time.monotonic()
    prepared, registry, args, root, windows = _load(context_path)
    if args.parallel_workers != 1:
        raise RuntimeError("finalize needs the sequential multistart path")
    registered = {init.start_id: init for init in registry.initializations}
    original = m0_fit.fit_single_initialization_with_strategy
    served: list[int] = []

    def from_cache(training, validation_, registry_, initialization, *a, **kw):
        sid = initialization.start_id
        if initialization != registered.get(sid) or sid in served:
            raise RuntimeError(f"window {window_id}: unexpected start request {sid}")
        with open(start_paths[sid], "rb") as handle:
            run = pickle.load(handle)["run"]
        served.append(sid)
        return run

    m0_fit.fit_single_initialization_with_strategy = from_cache
    try:
        summary = runner._fit_window(prepared, windows[window_id], registry, args, root)
    finally:
        m0_fit.fit_single_initialization_with_strategy = original
    if sorted(served) != sorted(registered):
        raise RuntimeError(f"window {window_id}: served {served}, expected all 8 starts")
    return summary.get("winner_start_id"), time.monotonic() - started


# --------------------------------------------------------------------------- planning (main process)
class _Capture(Exception):
    def __init__(self, train, validation, registry, kwargs):
        super().__init__("captured")
        self.payload = (tuple(train), tuple(validation), registry, kwargs)


class _Planned(Exception):
    pass


def plan_mouse(mouse: str, fingerprint: dict, output_dir: str, extra: tuple[str, ...],
               cache_root: Path = CACHE) -> dict:
    """Run the runner's main() up to its window loop, capture each unfinished
    window's exact multistart inputs, and stop."""
    cache = cache_root / mouse
    plan: dict = {"mouse": mouse, "windows": [], "done": 0}

    def planner(prepared, windows, registry, args, root):
        original_all = runner.fit_all_initializations

        def capture(train, validation, registry_, **kwargs):
            raise _Capture(train, validation, registry_, kwargs)

        runner.fit_all_initializations = capture
        try:
            for window in windows:
                try:
                    runner._fit_window(prepared, window, registry, args, root)
                    plan["done"] += 1  # resume_skip / post-fit handled by the runner
                except _Capture as captured:
                    train, validation, registry_, captured_kwargs = captured.payload
                    # Settings the runner did not pass take M0's own defaults.
                    defaults = inspect.signature(original_all).parameters
                    kwargs = {k: captured_kwargs.get(k, defaults[k].default) for k in START_KWARGS}
                    data_path = cache / f"window_{window.window_id:03d}" / "data.pkl"
                    _atomic_pickle((train, validation, registry_, kwargs), data_path)
                    plan["windows"].append({
                        "window_id": window.window_id, "data_path": str(data_path),
                        "kwargs": repr(sorted(kwargs.items()))})
        finally:
            runner.fit_all_initializations = original_all
        context_path = cache / "context.pkl"
        _atomic_pickle((prepared, registry, args, root, {w.window_id: w for w in windows}),
                       context_path)
        plan.update(context_path=str(context_path), registry=registry,
                    raw_sha=list(prepared.source_sha256))
        raise _Planned

    saved_argv, saved_run = sys.argv, runner._run_windows
    sys.argv = runner_argv(mouse, output_dir, extra)
    runner._run_windows = planner
    try:
        runner.main()
        raise RuntimeError(f"{mouse}: runner main() returned before its window loop")
    except _Planned:
        pass
    finally:
        sys.argv, runner._run_windows = saved_argv, saved_run

    registry = plan["registry"]
    identity = {
        "model_id": MODEL_ID, "mouse": mouse, **fingerprint,
        "registry_sha256": sha256(registry.config_path.read_bytes()).hexdigest(),
        "initialization_table_sha256": registry.initialization_table_sha256,
        "split_sha256": registry.split.assignment_sha256, "raw_sha256": plan["raw_sha"],
        "pool_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    for item in plan["windows"]:
        item["start_paths"], item["todo"] = {}, []
        for init in registry.initializations:
            sid = init.start_id
            path = Path(item["data_path"]).parent / f"start_{sid:02d}.pkl"
            item["start_paths"][sid] = str(path)
            meta = dict(identity, window_id=item["window_id"], start_id=sid, kwargs=item["kwargs"])
            if path.is_file():
                try:
                    with path.open("rb") as handle:
                        if pickle.load(handle)["meta"] == meta:
                            continue
                except Exception:  # noqa: BLE001
                    pass
            item["todo"].append((sid, meta))
    todo = sum(len(i["todo"]) for i in plan["windows"])
    log(f"{mouse}: {plan['done']} windows already complete, {len(plan['windows'])} to fit, "
        f"{todo} starts to run")
    return plan


# --------------------------------------------------------------------------- scheduler
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mice", nargs="+", choices=sorted(MICE))
    parser.add_argument("--workers", type=int, default=36)
    parser.add_argument("--plan-only", action="store_true", help="report what would run, fit nothing")
    parser.add_argument("--sliding-output-dir", default="results_sliding_window")
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--runner-arg", action="append", default=[],
                        help="extra runner argument (testing only), e.g. --runner-arg=--window-limit=2")
    options = parser.parse_args()
    if not 1 <= options.workers <= multiprocessing.cpu_count():
        raise SystemExit("--workers must be between 1 and the CPU count")
    if len(set(options.mice)) != len(options.mice):
        raise SystemExit("List each mouse once")

    fingerprint = kfrun.resume.fingerprint(REPO / "src")
    plans = [plan_mouse(m, fingerprint, options.sliding_output_dir, tuple(options.runner_arg),
                        options.cache_dir.expanduser().resolve())
             for m in options.mice]
    if options.plan_only:
        return 0

    # Window by window, alternating mice; finalize jobs jump the queue.
    queue: deque = deque()
    remaining: dict[tuple, int] = {}
    items: dict[tuple, dict] = {}
    rank = 0
    while any(rank < len(p["windows"]) for p in plans):
        for plan in plans:
            if rank < len(plan["windows"]):
                item = dict(plan["windows"][rank], context_path=plan["context_path"])
                ident = (plan["mouse"], item["window_id"])
                items[ident], remaining[ident] = item, len(item["todo"])
                for sid, meta in item["todo"]:
                    queue.append((ident, sid, ("start", item["data_path"], sid,
                                               item["start_paths"][sid], meta)))
        rank += 1
    for ident, count in remaining.items():
        if count == 0:
            queue.appendleft(_finalize_job(ident, items[ident]))

    total = sum(1 for job in queue if job[2][0] == "start")
    log(f"pool: {options.workers} workers, {total} starts, {len(items)} windows to finalize")
    failures = starts_done = windows_done = 0
    pending: dict = {}
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(options.workers, mp_context=context, initializer=_worker_init) as pool:
        while queue or pending:
            while queue and len(pending) < options.workers:
                ident, sid, job = queue.popleft()
                function = compute_start if job[0] == "start" else finalize_window
                pending[pool.submit(function, *job[1:])] = (ident, sid, job[0])
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                ident, sid, kind = pending.pop(future)
                try:
                    result = future.result()
                except Exception as error:  # noqa: BLE001
                    failures += 1
                    what = f"start {sid}" if kind == "start" else "finalize"
                    log(f"FAIL {ident[0]} window {ident[1]:03d} {what}: {type(error).__name__}: {error}")
                    remaining[ident] = -10**6  # never finalize a window with a failed start
                    continue
                if kind == "start":
                    starts_done += 1
                    log(f"start  {ident[0]} w{ident[1]:03d} s{sid:02d} {result[1]:.0f}s "
                        f"[{starts_done}/{total} starts]")
                    remaining[ident] -= 1
                    if remaining[ident] == 0:
                        queue.appendleft(_finalize_job(ident, items[ident]))
                else:
                    windows_done += 1
                    log(f"WINDOW {ident[0]} w{ident[1]:03d} complete winner={result[0]} "
                        f"post-fit {result[1]:.0f}s [{windows_done}/{len(items)} windows]")
    log(f"finished: {windows_done}/{len(items)} windows, {failures} failures")
    return 1 if failures else 0


def _finalize_job(ident: tuple, item: dict) -> tuple:
    return (ident, None, ("finalize", item["context_path"], ident[1], item["start_paths"]))


if __name__ == "__main__":
    raise SystemExit(main())
