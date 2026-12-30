#!/usr/bin/env python3
"""One shared pool of single-core start fits for MC16/MC17 sliding windows.

    python extra_tools/flat_start_pool.py MC16 --workers 36 KEY [KEY ...]

The normal launcher runs 4 windows x 8 starts, and each window waits for its
slowest start. Here every (model, window, start) is its own single-threaded
job in ONE pool of --workers processes: a core that finishes a start takes the
next start of any window of any listed model. When a window's 8 starts exist,
a "finalize" job (queued ahead of other starts) runs the runner's own
_fit_window, which selects the winner, writes fit_result.json, predictions,
figures and the manifest exactly as the normal path would.

Nothing on disk is edited: no src file, runner or config. The runners are only
patched in memory, so the src/runner fingerprints used by --resume are
unchanged. Each start is computed by calling the model's own
fit_*_all_initializations through its one-start-at-a-time path, so a start
fit here is the same computation as in the normal run (verified bit-identical
for sequential vs parallel starts).

Resume:
* windows already complete (and current) are skipped by the runner's own check;
* a start finished by this tool is cached in logs/flat_start_pool/ and reused
  only if source code, runner, registry, raw data, window and optimizer
  settings all match;
* a start JSON written by an earlier normal run (starts/ folder of an
  unfinished window) is reused if it is newer than every src/runner/registry/
  adapter file and rebuilds into an object that re-serialises to exactly the
  same JSON. Otherwise that start is refitted.

Convergence escalation (stage 2) is not cached and runs inside the finalize job.
After this tool, run the normal launcher once per model: every window then
resume-skips and it writes the global figures (scripts/run_flat_pool.sh does it).
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import dataclasses
from datetime import datetime
from hashlib import sha256
import importlib
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import sys
import time
import types
import typing

REPO = Path(__file__).resolve().parents[1]
for _d in (REPO / "extra_tools", REPO / "src", REPO / "scripts"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import run_mc16_mc17 as adapter  # noqa: E402  (installs the MC16/MC17 data adapter, also in workers)

# key -> (fit module, single-start function, multistart function, start file pattern)
FAMILIES = {
    "m1_stimulus_kernel": ("m1_stimulus_kernel_v1.fit", "fit_m1_stimulus_kernel_single_initialization",
                           "fit_m1_stimulus_kernel_all_initializations", "start_{:02d}/fit_result.json"),
    "m1_action_kernel": ("m1_action_kernel_v1.fit", "fit_m1_action_kernel_single_initialization",
                         "fit_m1_action_kernel_all_initializations", "start_{:02d}/fit_result.json"),
    "m1_previous_action_bias": ("m1_previous_action_bias_v1.fit", "fit_m1_previous_action_bias_single_initialization",
                                "fit_m1_previous_action_bias_all_initializations", "start_{:02d}/fit_result.json"),
    "m1_previous_wsls_bias": ("m1_previous_wsls_bias_v1.fit", "fit_m1_previous_wsls_bias_single_initialization",
                              "fit_m1_previous_wsls_bias_all_initializations", "start_{:02d}/fit_result.json"),
    "m2_static": ("m0_sensory_v1.model.fit", "fit_single_initialization_with_strategy",
                  "fit_all_initializations", "start_{:02d}.json"),
    "m2_dynamic": ("m2_dynamic_block_length_v1.fit", "fit_m2_dynamic_block_length_single_initialization",
                   "fit_m2_dynamic_block_length_all_initializations", "start_{:02d}.json"),
    "m2_previous_wsls_bias": ("m2_dynamic_previous_wsls_bias_v1.fit",
                              "fit_m2_dynamic_previous_wsls_bias_single_initialization",
                              "fit_m2_dynamic_previous_wsls_bias_all_initializations", "start_{:02d}.json"),
    "m2_previous_action_bias": ("m2_dynamic_previous_action_bias_v1.fit",
                                "fit_m2_dynamic_previous_action_bias_single_initialization",
                                "fit_m2_dynamic_previous_action_bias_all_initializations", "start_{:02d}.json"),
}
CACHE = REPO / "logs" / "flat_start_pool"
CALLBACKS = ("initial_callback", "epoch_callback", "completion_callback")


def log(message: str) -> None:
    print(f"{datetime.now():%F %T} {message}", flush=True)


def _sha_file(path: Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def _atomic_pickle(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    with tmp.open("wb") as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def runner_argv(mouse: str, key: str, output_dir: str = "results_sliding_window",
                extra: tuple[str, ...] = ()) -> list[str]:
    """Same runner arguments as scripts/_mc16_mc17_launch.sh, but one window
    process fitting its starts sequentially (used only by finalize jobs)."""
    stem, module_name, _loader, has_workflow, _kind = adapter.MODELS[key]
    argv = [module_name, "--raw-data-root", str(adapter.raw_root(mouse)),
            "--registry", str(adapter.registry_path(mouse, stem).relative_to(REPO)),
            "--sliding-output-dir", output_dir,
            "--single-output-dir", "results_single_session",
            "--window-parallel-workers", "1", "--optimizer", "lbfgs", "--resume", "--sliding-only",
            "--rolling-workers", "1", "--rolling-threads-per-worker", "1",
            "--single-session-workers", "32", "--single-session-threads-per-worker", "1"]
    if has_workflow:
        argv += ["--workflow", "full_session_matched"]
    return argv + list(extra)


# --------------------------------------------------------------------------- JSON -> run object
def _build(tp, value):
    if tp is typing.Any:
        return value
    if dataclasses.is_dataclass(tp):
        hints = typing.get_type_hints(tp)
        kwargs = {}
        for field in dataclasses.fields(tp):
            if not field.init:
                continue
            if field.name not in value:
                if field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING:
                    raise KeyError(field.name)
                continue
            kwargs[field.name] = _build(hints[field.name], value[field.name])
        return tp(**kwargs)
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if origin in (typing.Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        errors = []
        for option in (a for a in args if a is not type(None)):
            try:
                return _build(option, value)
            except Exception as error:  # noqa: BLE001
                errors.append(error)
        raise TypeError(f"no union member fits {value!r}: {errors}")
    if origin is typing.Literal:
        if value not in args:
            raise ValueError(f"{value!r} not in {args}")
        return value
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_build(args[0], item) for item in value)
        if len(args) != len(value):
            raise ValueError("tuple length mismatch")
        return tuple(_build(a, item) for a, item in zip(args, value))
    if origin is list:
        return [_build(args[0], item) for item in value]
    if origin is dict or tp is dict:
        return dict(value)
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(value)
        return float(value)
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(value)
        return value
    if tp is bool:
        if not isinstance(value, bool):
            raise TypeError(value)
        return value
    if tp is str:
        if not isinstance(value, str):
            raise TypeError(value)
        return value
    return value


def run_from_json(key: str, path: Path):
    """Rebuild a run object from a saved start JSON; None unless the rebuilt
    object serialises back to exactly the same JSON content."""
    module_name, single_name, *_ = FAMILIES[key]
    module = importlib.import_module(module_name)
    try:
        run_type = getattr(module, single_name).__annotations__["return"]
        if isinstance(run_type, str):  # resolve only the return type (others may be TYPE_CHECKING-only)
            run_type = eval(run_type, vars(module))  # noqa: S307  (our own source annotation)
    except Exception:  # noqa: BLE001
        return None
    try:
        text = path.read_text(encoding="utf-8")
        data = json.loads(text)
        run = _build(run_type, data)
        same = json.dumps(run.as_dict(), sort_keys=True) == json.dumps(data, sort_keys=True)
    except Exception:  # noqa: BLE001
        return None
    return run if same else None


# --------------------------------------------------------------------------- worker side
_CONTEXTS: dict[str, tuple] = {}
_DATA: dict[str, tuple] = {}


class _Done(Exception):
    def __init__(self, run):
        super().__init__("start finished")
        self.run = run


def _worker_init() -> None:
    try:  # die with the parent instead of fitting on as an orphan
        import ctypes
        import signal
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)
    except Exception:  # noqa: BLE001
        pass
    import torch
    torch.set_num_threads(1)


def _load(cache: dict, path: str):
    if path not in cache:
        if len(cache) > 8:
            cache.clear()
        with open(path, "rb") as handle:
            cache[path] = pickle.load(handle)
    return cache[path]


def compute_start(key: str, data_path: str, start_id: int, out_path: str, meta: dict) -> tuple:
    """Fit one registered start through the model's own sequential multistart path."""
    started = time.monotonic()
    module_name, single_name, all_name, _ = FAMILIES[key]
    fit_module = importlib.import_module(module_name)
    train, validation, registry, kwargs = _load(_DATA, data_path)
    original = getattr(fit_module, single_name)

    def only_target(training, validation_, registry_, initialization, *args, **kw):
        if initialization.start_id != start_id:
            return None  # placeholder; the loop is aborted at the target start
        raise _Done(original(training, validation_, registry_, initialization, *args, **kw))

    call = dict(kwargs, parallel_workers=1, output_directory=None)
    setattr(fit_module, single_name, only_target)
    try:
        getattr(fit_module, all_name)(train, validation, registry, **call)
    except _Done as done:
        run = done.run
    else:
        raise RuntimeError(f"{key}: start {start_id} was never reached")
    finally:
        setattr(fit_module, single_name, original)
    _atomic_pickle({"meta": meta, "run": run}, Path(out_path))
    return key, data_path, start_id, time.monotonic() - started


def finalize_window(key: str, context_path: str, data_path: str, window_id: int,
                    start_paths: dict[int, str]) -> tuple:
    """Run the runner's own _fit_window with the cached starts."""
    started = time.monotonic()
    module_name, single_name, *_ = FAMILIES[key]
    fit_module = importlib.import_module(module_name)
    runner = importlib.import_module(adapter.MODELS[key][1])
    prepared, registry, args, root, windows = _load(_CONTEXTS, context_path)
    window = windows[window_id]
    registered = {init.start_id: init for init in registry.initializations}
    original = getattr(fit_module, single_name)
    served: list[int] = []

    def from_cache(training, validation_, registry_, initialization, *a, **kw):
        sid = initialization.start_id
        if initialization != registered.get(sid) or sid in served:
            return original(training, validation_, registry_, initialization, *a, **kw)  # escalation
        if kw.get("initial_callback") is not None:
            raise RuntimeError("cached start cannot replay an initial_callback")
        with open(start_paths[sid], "rb") as handle:
            run = pickle.load(handle)["run"]
        if kw.get("epoch_callback") is not None:
            for record in run.history:
                kw["epoch_callback"](record)
        served.append(sid)
        return run

    setattr(fit_module, single_name, from_cache)
    try:
        summary = runner._fit_window(prepared, window, registry, args, root)
    finally:
        setattr(fit_module, single_name, original)
    if sorted(served) != sorted(registered):
        raise RuntimeError(f"{key} window {window_id}: cached starts served {served}, expected all 8")
    return key, window_id, summary.get("winner_start_id"), time.monotonic() - started


# --------------------------------------------------------------------------- planning (main process)
class _Capture(Exception):
    def __init__(self, train, validation, registry, kwargs):
        super().__init__("captured")
        self.payload = (tuple(train), tuple(validation), registry, kwargs)


class _Planned(Exception):
    pass


def _newest_input_mtime(key: str, registry_file: Path) -> float:
    files = list((REPO / "src").rglob("*.py"))
    files += [REPO / "scripts" / f"{adapter.MODELS[key][1]}.py", registry_file,
              REPO / "extra_tools" / "run_mc16_mc17.py", REPO / "extra_tools" / "run_yh24lg_expanded.py"]
    return max(p.stat().st_mtime for p in files if p.exists())


def plan_model(mouse: str, key: str, source_sha: str, cache_root: Path,
               output_dir: str, extra: tuple[str, ...]) -> dict:
    """Run the runner's own main() up to its window loop, capture the exact
    multistart inputs of every window that still needs fitting, and stop."""
    runner = importlib.import_module(adapter.MODELS[key][1])
    _, single_name, all_name, start_pattern = FAMILIES[key]
    cache = cache_root / mouse / key
    plan: dict = {"key": key, "windows": [], "done": 0}

    def planner(prepared, windows, registry, args, root):
        original_all = getattr(runner, all_name)
        for window in windows:
            def capture(train, validation, registry_, **kwargs):
                raise _Capture(train, validation, registry_, kwargs)
            setattr(runner, all_name, capture)
            try:
                runner._fit_window(prepared, window, registry, args, root)
                plan["done"] += 1  # resume_skip (or post-fit only) handled by the runner itself
            except _Capture as captured:
                train, validation, registry_, kwargs = captured.payload
                kwargs = {k: v for k, v in kwargs.items() if k not in CALLBACKS}
                data_path = cache / f"window_{window.window_id:03d}" / "data.pkl"
                _atomic_pickle((train, validation, registry_, kwargs), data_path)
                plan["windows"].append({
                    "window_id": window.window_id, "data_path": str(data_path),
                    "starts_dir": root / window.directory_name / "starts",
                    "kwargs_repr": repr(sorted(kwargs.items())),
                })
            finally:
                setattr(runner, all_name, original_all)
        context_path = cache / "context.pkl"
        _atomic_pickle((prepared, registry, args, root, {w.window_id: w for w in windows}), context_path)
        plan.update(context_path=str(context_path), registry=registry,
                    source_files_sha=list(prepared.source_sha256),
                    registry_file=Path(args.registry).resolve())
        raise _Planned

    saved_argv, saved_run = sys.argv, runner._run_windows
    sys.argv = runner_argv(mouse, key, output_dir, extra)
    runner._run_windows = planner
    try:
        runner.main()
        raise RuntimeError(f"{key}: runner main() returned before its window loop")
    except _Planned:
        pass
    finally:
        sys.argv, runner._run_windows = saved_argv, saved_run

    runner_sha = _sha_file(REPO / "scripts" / f"{adapter.MODELS[key][1]}.py")
    registry_sha = _sha_file(plan["registry_file"])
    newest = _newest_input_mtime(key, plan["registry_file"])
    reused_json = 0
    for item in plan["windows"]:
        item["meta"] = meta_base = {
            "key": key, "mouse": mouse, "window_id": item["window_id"], "source_code_sha256": source_sha,
            "runner_sha256": runner_sha, "registry_file_sha256": registry_sha,
            "raw_source_sha256": plan["source_files_sha"], "kwargs": item["kwargs_repr"],
            "starts_dir": str(item["starts_dir"])}
        item["start_paths"], item["todo"] = {}, []
        for init in plan["registry"].initializations:
            sid = init.start_id
            path = Path(item["data_path"]).parent / f"start_{sid:02d}.pkl"
            item["start_paths"][sid] = str(path)
            meta = dict(meta_base, start_id=sid)
            if path.is_file():
                try:
                    with path.open("rb") as handle:
                        if pickle.load(handle)["meta"] == meta:
                            continue
                except Exception:  # noqa: BLE001
                    pass
            old = item["starts_dir"] / start_pattern.format(sid)
            if old.is_file() and old.stat().st_mtime > newest:
                run = run_from_json(key, old)
                if run is not None and run.start_id == sid:
                    _atomic_pickle({"meta": meta, "run": run, "from_json": str(old)}, path)
                    reused_json += 1
                    continue
            item["todo"].append((sid, meta))
    todo = sum(len(i["todo"]) for i in plan["windows"])
    log(f"{key}: {plan['done']} windows already complete, {len(plan['windows'])} to fit, "
        f"{todo} starts to run ({reused_json} reused from earlier runs' start files)")
    return plan


# --------------------------------------------------------------------------- scheduler
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mouse", choices=adapter.MICE)
    parser.add_argument("keys", nargs="+", choices=sorted(FAMILIES))
    parser.add_argument("--workers", type=int, default=36)
    parser.add_argument("--plan-only", action="store_true", help="report what would run, fit nothing")
    parser.add_argument("--sliding-output-dir", default="results_sliding_window")
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--runner-arg", action="append", default=[],
                        help="extra runner argument (testing only), e.g. --runner-arg=--window-limit=2")
    options = parser.parse_args()
    if options.workers < 1 or options.workers > multiprocessing.cpu_count():
        raise SystemExit("--workers must be between 1 and the CPU count")

    from _resume_staleness import source_code_sha256
    source_sha = source_code_sha256(REPO / "src")
    plans = [plan_model(options.mouse, key, source_sha, options.cache_dir.resolve(),
                        options.sliding_output_dir, tuple(options.runner_arg)) for key in options.keys]
    if options.plan_only:
        return 0

    # Start jobs ordered window by window, alternating models, so windows
    # complete steadily; finalize jobs jump the queue.
    queue: deque = deque()
    remaining: dict[tuple, int] = {}
    items: dict[tuple, dict] = {}
    rank = 0
    while True:
        added = False
        for plan in plans:
            if rank < len(plan["windows"]):
                item = plan["windows"][rank]
                ident = (plan["key"], item["window_id"])
                items[ident], remaining[ident] = (dict(item, context_path=plan["context_path"]),
                                                  len(item["todo"]))
                for sid, meta in item["todo"]:
                    queue.append((ident, sid, ("start", plan["key"], item["data_path"], sid,
                                               item["start_paths"][sid], meta)))
                added = True
        if not added:
            break
        rank += 1
    for ident, count in remaining.items():
        if count == 0:
            queue.appendleft(_finalize_job(ident, items[ident]))

    total_starts = sum(1 for job in queue if job[2][0] == "start")
    log(f"pool: {options.workers} workers, {total_starts} starts, {len(items)} windows to finalize")
    failures = 0
    starts_done = windows_done = 0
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
                    log(f"start  {ident[0]} w{ident[1]:03d} s{sid:02d} {result[3] / 3600:.2f}h "
                        f"[{starts_done}/{total_starts} starts]")
                    remaining[ident] -= 1
                    if remaining[ident] == 0:
                        queue.appendleft(_finalize_job(ident, items[ident]))
                else:
                    windows_done += 1
                    log(f"WINDOW {ident[0]} w{ident[1]:03d} complete winner={result[2]} "
                        f"post-fit {result[3] / 60:.1f}min [{windows_done}/{len(items)} windows]")
    log(f"finished: {windows_done}/{len(items)} windows, {failures} failures")
    return 1 if failures else 0


def _finalize_job(ident: tuple, item: dict) -> tuple:
    return (ident, None, ("finalize", ident[0], item["context_path"], item["data_path"],
                          ident[1], item["start_paths"]))


if __name__ == "__main__":
    raise SystemExit(main())
