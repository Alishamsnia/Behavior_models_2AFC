"""Resume fingerprint for the fixed-kappa model.

M0's runner fingerprints only ``src/``. This model's code lives outside
``src/`` so that adding it does not make every other model's saved windows
stale. The fingerprint therefore adds a hash of this package, the runner
scripts and the subject adapters that this model actually executes.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from _resume_staleness import source_code_sha256

REPO = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = Path(__file__).resolve().parent
EXTRA_FILES = (
    "scripts/run_m0_sensory_kappa_fixed_1_sliding_window.py",
    "scripts/run_m0_sliding_window.py",
    "scripts/_resume_staleness.py",
    "extra_tools/run_mc16_mc17.py",
    "extra_tools/run_yh24lg_expanded.py",
    "extra_tools/run_yh24lg_m0.py",
)


def extension_code_sha256() -> str:
    digest = sha256()
    paths = sorted(PACKAGE_ROOT.rglob("*.py")) + [REPO / name for name in EXTRA_FILES]
    for path in paths:
        digest.update(path.relative_to(REPO).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def fingerprint(source_root: Path) -> dict[str, str]:
    return {
        "source_code_sha256": source_code_sha256(source_root),
        "kappa_fixed_extension_sha256": extension_code_sha256(),
    }


def manifest_fingerprint_for_write(resumed_from_saved_fit, previous_manifest, registry, source_root):
    """Same contract as M0's helper, with the extension hash added."""

    if resumed_from_saved_fit:
        return (previous_manifest or {}).get("resume_fingerprint")
    return fingerprint(Path(source_root))


def manifest_fingerprint_is_stale(previous_manifest, registry, source_root) -> bool:
    """Stale unless the saved fingerprint matches all current hashes.

    Unlike M0's legacy helper, a manifest without the fingerprint is stale:
    every manifest of this new model is written with one.
    """

    if not previous_manifest:
        return False
    saved = previous_manifest.get("resume_fingerprint")
    if not isinstance(saved, dict):
        return True
    return saved != fingerprint(Path(source_root))
