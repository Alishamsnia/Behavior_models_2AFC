#!/usr/bin/env python3
"""Prepare the complete-session (2026-12-22) cohort for the Phonix runs.

New file only. Nothing under src/, scripts/, extra_tools/, isolated_models/,
model_extensions/ or config/ is read for writing; every output goes under
Phonix/config/.  Same recipe as ``extra_tools/run_mc16_mc17.py prepare`` (the
recipe used to onboard MC16/MC17), applied to the user's
``config/subjects/<mouse>_complete_sessions_20261222.json`` lists:

1. load every listed session through the unchanged data preparation (with the
   Phonix adapters), audit it, and require that every listed session is kept;
2. freeze a chronological 70/15/15 split CSV + its JSON sidecar;
3. re-estimate task moments from all presented trials of the listed sessions;
4. clone the mouse's existing registries (MC08 -> MC06's, MC15 -> MC17's,
   because those have the same thin-override structure) and rewrite only
   subject, session manifest, split, task moments and checksummed cross
   references.  Static artifacts (start tables, base templates) are copied
   byte-for-byte and their checksums verified.

Usage:  python Phonix/tools/prepare_cohort.py MC06 [MC07 ...] [--data-root DIR]
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phonix_adapters  # noqa: E402,F401  (installs data adapters before data preparation is used)
from phonix_adapters import PHONIX, REPO  # noqa: E402
from m0_sensory_v1.data import preparation  # noqa: E402

COHORT = "complete_20261222"
OUT = PHONIX / "config"
DEFAULT_DATA = Path("/home/ihsan/Desktop/data/Georgia_Tech/2AFC/Data/Behavior")
RAW_DIR = {"MC06": "SCHR_MC06", "MC07": "SCHR_MC07", "MC08": "SCHR_MC08", "MC15": "MC15",
           "MC17": "MC17_SChR", "YH24LG": "YH24LG"}
TEMPLATE = {"MC06": "MC06", "MC07": "MC07", "MC08": "MC06", "MC15": "MC17", "MC17": "MC17",
            "YH24LG": "YH24LG"}
MICE = tuple(RAW_DIR)

CONFIG_STEMS = (
    "m0_sensory_v1", "m2_hmm_static_v1", "m0_sensory_v1_kappa_fixed_1",
    "extended_wsls_v1", "extended_action_v1", "pure_dynamic_block_length_v1",
    "m1_action_kernel_v1", "m1_stimulus_kernel_v1", "m2_dynamic_block_length_v1",
    "m5_joint_dynamic_wslsHist_action_hist_v1", "m5_pure_joint_dynamic_wslsHist_action_hist_v1",
    "m5_joint_dynamic_wslsHist_v1", "m5_joint_dynamic_action_hist_v1",
    "m5_joint_wslsHist_action_hist_v1", "m5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1_v1",
)
PURE_BIAS_STEMS = ("pure_bias_v1",)
NO_LAPSE_STEMS = ("m5_joint_dynamic_wslsHist_action_hist_no_short_lapse_v1",
                  "m5_joint_dynamic_wslsHist_action_hist_no_long_lapse_v1")
ALL_STEMS = CONFIG_STEMS + PURE_BIAS_STEMS + NO_LAPSE_STEMS
_SUFFIX = re.compile(r"_(mc06|mc07|mc08|mc15|mc16|mc17|yh24lg)$")


def _dump(obj) -> str:
    return json.dumps(obj, indent=2) + "\n"


def _digest(text: str | bytes) -> str:
    return sha256(text.encode() if isinstance(text, str) else text).hexdigest()


def _stem_of(file_name: str) -> str | None:
    """Registry stem of a referenced registry file name, or None for other artifacts."""
    stem = _SUFFIX.sub("", Path(file_name).name.removesuffix(".json"))
    return stem if stem in ALL_STEMS else None


def template_path(stem: str, mouse: str) -> Path:
    low = TEMPLATE[mouse].lower()
    if stem in PURE_BIAS_STEMS:
        return REPO / f"isolated_models/config/{stem}_{low}.json"
    if stem in NO_LAPSE_STEMS:
        return REPO / f"isolated_models/config/m5_joint_no_lapse_v1/{stem}_{low}.json"
    return REPO / f"config/{stem}_{low}.json"


def output_path(stem: str, mouse: str) -> Path:
    return OUT / f"{stem}_{mouse.lower()}.json"


class Writer:
    """Collects every output file, refuses to change an existing different file."""

    def __init__(self):
        self.files: dict[Path, bytes] = {}

    def put(self, path: Path, data: str | bytes):
        data = data.encode() if isinstance(data, str) else data
        if path in self.files and self.files[path] != data:
            raise RuntimeError(f"two different contents generated for {path}")
        self.files[path] = data

    def copy_artifact(self, source: Path, target: Path, expected_sha: str | None):
        data = source.read_bytes()
        if expected_sha is not None and _digest(data) != expected_sha:
            raise RuntimeError(f"checksum mismatch in source artifact {source}")
        self.put(target, data)

    def copy_static(self, relative: str, expected_sha: str | None):
        """Copy a repository-root-relative static artifact (e.g. a start table) into
        Phonix at the same relative path, following any checksummed references it
        contains (M2 start tables declare their M1 source table, and so on)."""
        self.copy_artifact(REPO / relative, PHONIX / relative, expected_sha)
        if relative.endswith(".json"):
            def walk(x):
                if isinstance(x, dict):
                    if {"file", "sha256"} <= set(x) and isinstance(x["file"], str) and "/" in x["file"]:
                        if _stem_of(x["file"]) is not None:
                            raise RuntimeError(f"static artifact {relative} references registry {x['file']}")
                        self.copy_static(x["file"], x["sha256"])
                    for v in x.values():
                        walk(v)
                elif isinstance(x, list):
                    for v in x:
                        walk(v)
            walk(json.loads((REPO / relative).read_text()))

    def flush(self):
        for path, data in self.files.items():
            if path.exists() and path.read_bytes() != data:
                raise RuntimeError(f"Existing Phonix artifact differs; refusing to overwrite: {path}")
        for path, data in self.files.items():
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)


def copy_base_template(writer: Writer, template_file: Path, name: str):
    """Copy an ``extends`` base byte-for-byte plus the static artifacts it references.

    Registry references inside a base are always overridden by the mouse file and
    are therefore not copied (the loaders' checks below prove this)."""
    source = template_file.parent / name
    writer.copy_artifact(source, OUT / name, None)
    base = json.loads(source.read_text())
    root_style = "repo" if template_file.parent.name == "config" and template_file.parent.parent.name == "isolated_models" else "config"

    def walk(x):
        if isinstance(x, dict):
            if {"file", "sha256"} <= set(x) and _stem_of(x["file"]) is None and "splits/" not in x["file"]:
                if root_style == "config":
                    writer.copy_static(x["file"], x["sha256"])
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(base)
    if "extends" in base:
        copy_base_template(writer, source, base["extends"])


def build_registries(mouse: str, info: dict, writer: Writer) -> dict[str, str]:
    """Build every registry for one mouse; returns stem -> text."""
    low, tmpl = mouse.lower(), TEMPLATE[mouse]
    built: dict[str, str] = {}

    def build(stem: str) -> str:
        if stem in built:
            return built[stem]
        source = template_path(stem, mouse)
        cfg = json.loads(source.read_text())
        repo_rooted = stem in PURE_BIAS_STEMS  # pure_bias resolves artifacts from the repository root

        def rewrite(x, key=None):
            if isinstance(x, dict):
                if "assignment_file" in x:  # split block
                    x["version"] = info["split_version"]
                    x["assignment_file"] = f"config/splits/{info['split_version']}.csv"
                    if "assignment_sha256" in x:
                        x["assignment_sha256"] = info["split_sha256"]
                    return x
                if {"file", "sha256"} <= set(x):
                    ref = x["file"]
                    ref_stem = _stem_of(ref)
                    if ref_stem is not None:
                        text = build(ref_stem)
                        name = output_path(ref_stem, mouse).name
                        if "/" not in ref:
                            x["file"] = name
                        elif repo_rooted:
                            x["file"] = f"Phonix/config/{name}"
                        else:
                            x["file"] = f"config/{name}"
                        x["sha256"] = _digest(text)
                    elif repo_rooted:
                        if not (REPO / ref).is_file() or _digest((REPO / ref).read_bytes()) != x["sha256"]:
                            raise RuntimeError(f"{source}: static artifact {ref} missing or changed")
                    else:
                        writer.copy_static(ref, x["sha256"])
                    return x
                for k in list(x):
                    if k == "task_moments":
                        x[k] = info["moments"]
                    elif k == "subject_id":
                        x[k] = mouse
                    elif k == "session_source_manifest":
                        x[k] = f"config/subjects/{info['manifest_name']}"
                    elif k == "source_registries":
                        x[k] = {n: output_path(_stem_of(v), mouse).name for n, v in x[k].items()}
                        for v in x[k].values():
                            build(_stem_of(v))
                    elif k == "base_registry" and isinstance(x[k], str):
                        x[k] = output_path(_stem_of(x[k]), mouse).name
                        build(_stem_of(x[k]))
                    elif k == "extends":
                        copy_base_template(writer, source, x[k])
                    elif k == "description" and isinstance(x[k], str):
                        x[k] = x[k].replace(tmpl, mouse).replace(tmpl.lower(), low)
                    else:
                        x[k] = rewrite(x[k], k)
                return x
            if isinstance(x, list):
                return [rewrite(v) for v in x]
            return x

        rewrite(cfg)
        text = _dump(cfg)
        if tmpl != mouse and re.search(tmpl, text, re.IGNORECASE):
            raise RuntimeError(f"{stem}: template mouse {tmpl} still referenced for {mouse}")
        built[stem] = text
        writer.put(output_path(stem, mouse), text)
        return text

    for stem in ALL_STEMS:
        build(stem)
    return built


def audit_and_split(mouse: str, data_root: Path, writer: Writer) -> dict:
    from m0_sensory_v1.data.splits import create_chronological_splits
    from m0_sensory_v1.data.task_moments import estimate_task_moments
    from m0_sliding_window_v1 import build_sliding_windows
    from m0_sliding_window_v1.experiment import partition_final_two_blocks

    low = mouse.lower()
    manifest_src = REPO / f"config/subjects/{low}_complete_sessions_20261222.json"
    manifest = json.loads(manifest_src.read_text())
    ids = list(manifest["session_ids"])
    if len(ids) != len(set(ids)) or manifest["mouse_id"] != mouse:
        raise RuntimeError(f"{mouse}: bad session list")
    raw = data_root / RAW_DIR[mouse]
    paths = [raw / f"{i}.mat" for i in ids]
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(p)
    print(f"{mouse}: auditing {len(ids)} listed sessions from {raw} (no fitting)", flush=True)
    data = preparation.prepare_dataset(paths, require_legacy_isi_bins=True)
    c = data.canonical_trials
    if list(data.sessions["session_id"]) != ids:
        raise RuntimeError(f"{mouse}: session list is not chronological or a session was not parsed")
    dropped = data.sessions.loc[~data.sessions["included_in_model_trials"].astype(bool), "session_id"].tolist()
    if dropped:
        raise RuntimeError(f"{mouse}: listed sessions dropped by data preparation: {dropped}")
    if not c["mouse_id"].eq(mouse).all():
        raise RuntimeError(f"{mouse}: unexpected mouse id in trials")
    # Legacy V_1 files encode the normal contingency as index 2 (every previously fitted
    # MC06/07/08/YH24LG session does); the 202606 adapter maps it to 1 and itself rejects
    # any non-normal 202606 session. Require one value per file format.
    fmt = c["session_id"].astype(str).str.contains("_202606_").map({True: "202606", False: "legacy_V"})
    contingency = {f: sorted(int(v) for v in c.loc[fmt.eq(f), "contingency_index"].unique()) for f in fmt.unique()}
    if any(len(v) != 1 for v in contingency.values()):
        raise RuntimeError(f"{mouse}: mixed contingency within a file format: {contingency}")
    if c[["duration_s", "category_long", "true_block"]].isna().any().any():
        raise RuntimeError(f"{mouse}: missing duration, category or block")
    overlap = bool(c.loc[c.category_long.eq(0), "duration_s"].max() >= c.loc[c.category_long.eq(1), "duration_s"].min())
    for _, frame in c.groupby("session_id", sort=False):
        partition_final_two_blocks(frame)
    block_p = {}
    for block, (lo, hi) in {"N": (.40, .60), "S": (.1, .35), "L": (.65, .9)}.items():
        p = float(c.loc[c.true_block.eq(block), "category_long"].astype(float).mean())
        block_p[block] = round(p, 4)
        if not lo < p < hi:
            raise RuntimeError(f"{mouse}: block {block} code mapping inconsistent: P(long)={p:.3f}")
    version = f"chronological_70_15_15_{low}_{COHORT}_v1"
    assign = create_chronological_splits(data.sessions, split_version=version)
    assign["session_date"] = assign["session_date"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    csv = assign.to_csv(index=False, lineterminator="\n")
    digest = _digest(csv)
    windows = build_sliding_windows(assign)
    moments = estimate_task_moments(
        c, source=f"All presented category/duration pairs from the {len(ids)} sessions in "
                  f"{manifest_src.name}").as_dict()
    counts = {k: int(v) for k, v in assign["split_role"].value_counts().to_dict().items()}
    template_m0 = json.loads(template_path("m0_sensory_v1", mouse).read_text())
    split_dir = OUT / "splits"
    writer.put(split_dir / f"{version}.csv", csv)
    writer.put(split_dir / f"{version}.json", _dump({
        "split_version": version, "policy": "chronological_per_mouse_largest_remainder",
        "proportions": template_m0["split"]["proportions"], "tie_priority": template_m0["split"]["tie_priority"],
        "assignment_file": f"{version}.csv", "assignment_sha256": digest,
        "source": f"All {len(ids)} sessions of {manifest_src.name}",
        "source_session_manifest": f"../subjects/{manifest_src.name}",
        "excluded_before_split": [], "counts_by_mouse": {mouse: {"total": len(assign), **counts}},
        "locked_test_evaluated": False}))
    writer.copy_artifact(manifest_src, OUT / "subjects" / manifest_src.name, None)
    return {"mouse": mouse, "sessions": len(ids), "trials": int(len(c)),
            "valid_choices": int(len(data.model_trials)), "windows": len(windows),
            "split_version": version, "split_sha256": digest, "split_counts": counts,
            "moments": moments, "manifest_name": manifest_src.name, "block_p_long": block_p,
            "short_long_duration_overlap": overlap, "template_mouse": TEMPLATE[mouse],
            "contingency_index_by_format": contingency,
            "first_session": ids[0], "last_session": ids[-1]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mice", nargs="+", choices=MICE)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    args = ap.parse_args()
    summary_path = PHONIX / "cohort_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for mouse in args.mice:
        writer = Writer()
        info = audit_and_split(mouse, args.data_root, writer)
        built = build_registries(mouse, info, writer)
        writer.flush()
        info["registries"] = {s: output_path(s, mouse).name for s in built}
        summary[mouse] = info
        summary_path.write_text(_dump(summary))
        print(f"{mouse} ready: {info['sessions']} sessions, {info['trials']} trials, "
              f"{info['valid_choices']} valid choices, {info['windows']} windows, "
              f"{len(built)} registries, split {info['split_counts']}", flush=True)
        print(f"  moments: {info['moments']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
