#!/usr/bin/env python3
"""YH24LG filename adapter and setup for the unchanged M0 sliding runner.

Only metadata parsing is adapted. Trial extraction, contingency normalization,
model fitting, convergence checks, figures and output layout use existing code.
The adapter is installed at import time so multiprocessing spawn inherits it.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
import re
import sys

REPO = Path(__file__).resolve().parents[1]
for directory in (REPO / "src", REPO / "scripts"):
    sys.path.insert(0, str(directory))

from m0_sensory_v1.data import preparation  # noqa: E402

_original_parse = preparation.parse_behavior_file_path
_yh24_pattern = re.compile(
    r"^YH24LG_block_single_interval_discrimination_(V_\d+)_(\d{8}_\d{6})$"
)


def parse_yh24lg_path(path):
    source = Path(path)
    match = _yh24_pattern.fullmatch(source.stem)
    if match is None:
        return _original_parse(path)
    return preparation.SessionFileMetadata(
        mouse_id="YH24LG",
        session_id=source.stem,
        task_version=match.group(1),
        session_date=datetime.strptime(match.group(2), "%Y%m%d_%H%M%S"),
    )


preparation.parse_behavior_file_path = parse_yh24lg_path

import run_m0_sliding_window as runner  # noqa: E402
from m0_sensory_v1.data.splits import create_chronological_splits  # noqa: E402
from m0_sensory_v1.data.task_moments import estimate_task_moments  # noqa: E402
from m0_sensory_v1.registry import load_model_registry  # noqa: E402
from m0_sliding_window_v1 import build_sliding_windows  # noqa: E402
from m0_sliding_window_v1.experiment import partition_session_blocks  # noqa: E402

SESSION_MANIFEST = REPO / "config/subjects/yh24lg_user_selected_sessions.json"
REGISTRY = REPO / "config/m0_sensory_v1_yh24lg.json"
SPLIT = REPO / "config/splits/chronological_70_15_15_yh24lg_v1.csv"


def _spawn_probe(path, depth):
    """Check the same two spawn levels used by windows and optimizer starts."""
    if depth:
        with ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            return pool.submit(_spawn_probe, path, depth - 1).result()
    metadata = preparation.parse_behavior_file_path(path)
    # Ensure unrelated subject filenames still use the original parser.
    other = preparation.parse_behavior_file_path(
        "MC08_SChR2_block_single_interval_discrimination_V_1_20250807_161922.mat"
    )
    if metadata.mouse_id != "YH24LG" or other.mouse_id != "MC08":
        raise RuntimeError("Filename adapter failed in a spawned worker")
    return metadata.session_id


def _freeze_artifacts(artifacts):
    """Validate every existing artifact before creating any missing artifact."""
    for path, content in artifacts.items():
        if path.exists() and path.read_text() != content:
            raise RuntimeError(f"Existing frozen artifact differs; refusing to overwrite: {path}")
    for path, content in artifacts.items():
        if not path.exists():
            with path.open("x", encoding="utf-8") as handle:
                handle.write(content)


def prepare(raw_root):
    manifest = json.loads(SESSION_MANIFEST.read_text())
    session_ids = manifest["session_ids"]
    if manifest["mouse_id"] != "YH24LG" or len(session_ids) != 48 or len(set(session_ids)) != 48:
        raise RuntimeError("Expected the exact 48-session YH24LG manifest")
    if session_ids != sorted(session_ids):
        raise RuntimeError("YH24LG manifest must be chronological")
    paths = [raw_root / f"{session_id}.mat" for session_id in session_ids]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    print("Auditing the 48 exact YH24LG sessions; no fitting in this stage.", flush=True)
    prepared = preparation.prepare_dataset(paths, require_legacy_isi_bins=True)
    if not prepared.sessions["included_in_model_trials"].all():
        raise RuntimeError("A requested session failed the existing duration-level filter")
    canonical = prepared.canonical_trials
    if not canonical["contingency_index"].eq(1).all():
        raise RuntimeError("YH24LG contingency metadata differs from the audited cohort")
    if not canonical["mouse_id"].eq("YH24LG").all():
        raise RuntimeError("Unexpected subject in prepared data")
    for category in (0, 1):
        durations = canonical.loc[canonical["category_long"].eq(category), "duration_s"]
        lower, upper = ((0.2, 0.8), (1.7, 2.3))[category]
        if durations.empty or not durations.between(lower - 1e-9, upper + 1e-9).all():
            raise RuntimeError("Canonical categories do not match short/long duration support")
    # Match the existing runner's block preparation, without reloading files.
    for _, frame in canonical.groupby("session_id", sort=False):
        partition_session_blocks(frame)
    assignments = create_chronological_splits(
        prepared.sessions, split_version="chronological_70_15_15_yh24lg_v1"
    )
    assignments["session_date"] = assignments["session_date"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    csv_text = assignments.to_csv(index=False, lineterminator="\n")
    checksum = sha256(csv_text.encode()).hexdigest()
    windows = build_sliding_windows(assignments)
    if len(windows) != 36:
        raise RuntimeError("Expected 36 chronological 9/3/1 windows")
    moments = estimate_task_moments(
        canonical,
        source="All presented category/duration pairs from the 48 user-selected YH24LG sessions",
    )
    # Copy the existing subject settings, including all eight starts and gates.
    config = json.loads((REPO / "config/m0_sensory_v1_mc07.json").read_text())
    config["subject_id"] = "YH24LG"
    config["session_source_manifest"] = str(SESSION_MANIFEST.relative_to(REPO))
    config["task_moments"] = moments.as_dict()
    config["split"].update(
        version="chronological_70_15_15_yh24lg_v1",
        assignment_file=str(SPLIT.relative_to(REPO)),
        assignment_sha256=checksum,
    )
    counts = assignments["split_role"].value_counts().to_dict()
    split_manifest = {
        "split_version": config["split"]["version"],
        "policy": "chronological_per_mouse_largest_remainder",
        "proportions": config["split"]["proportions"],
        "tie_priority": config["split"]["tie_priority"],
        "assignment_file": SPLIT.name,
        "assignment_sha256": checksum,
        "source": "Exact 48 user-selected YH24LG sessions; all pass the legacy duration-level filter",
        "source_session_manifest": "../subjects/yh24lg_user_selected_sessions.json",
        "excluded_before_split": [],
        "counts_by_mouse": {"YH24LG": {"total": len(assignments), **counts}},
        "locked_test_evaluated": False,
    }
    _freeze_artifacts({
        SPLIT: csv_text,
        SPLIT.with_suffix(".json"): json.dumps(split_manifest, indent=2) + "\n",
        REGISTRY: json.dumps(config, indent=2) + "\n",
    })
    registry = load_model_registry(REGISTRY)
    if len(registry.initializations) != 8:
        raise RuntimeError("Expected the same eight registered M0 starts")
    if _spawn_probe(str(paths[0]), 2) != session_ids[0]:
        raise RuntimeError("Spawned metadata differs from session manifest")
    print(
        f"Ready: {len(assignments)} sessions, {len(canonical)} trials, "
        f"{len(prepared.model_trials)} valid choices, {len(windows)} windows; "
        "contingency normalization and nested spawn checked.",
        flush=True,
    )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--prepare-only":
        prepare(Path(sys.argv[2]).expanduser().resolve())
    else:
        raise SystemExit(runner.main())
