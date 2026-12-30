"""Strict resume provenance for Pure_bias_v1, without touching legacy fingerprints.

Same contract as ``extended_wsls_two_rates_v1.resume``: a manifest is current
only if its saved ``implementation_sha256`` equals the live one, and a run pins
the hash at start-up and refuses to stamp results if the code changes while it
is fitting. The hash covers ``src/`` (exactly as every src-based model's
fingerprint does), this model's own package and registry files, its runner,
and the subject adapters it executes. Registry inputs outside these files
(the per-subject M0 registries, the M0 start table, split CSVs) are already
pinned by sha256 inside this model's registry files and by
``result_registry_is_stale``.
"""
from hashlib import sha256
from pathlib import Path

from _resume_staleness import result_registry_is_stale, source_code_sha256  # noqa: F401  (re-exported)

REPO = Path(__file__).resolve().parents[2]
ISOLATED = REPO / "isolated_models"
EXTRA_FILES = (
    "scripts/run_pure_bias_sliding_window.py",
    "scripts/_resume_staleness.py",
    "extra_tools/run_pure_bias.py",
    "extra_tools/run_mc16_mc17.py",
    "extra_tools/run_yh24lg_expanded.py",
    "extra_tools/run_yh24lg_m0.py",
)


def implementation_sha256():
    digest = sha256(source_code_sha256(REPO / "src").encode())
    files = [path for path in ISOLATED.rglob("*.py") if "__pycache__" not in path.parts]
    files += list((ISOLATED / "config").rglob("*.json"))
    files += [REPO / name for name in EXTRA_FILES]
    for path in sorted(set(files)):
        digest.update(str(path.relative_to(REPO)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


_PINNED_IMPLEMENTATION = None


def pin_implementation(expected=None):
    global _PINNED_IMPLEMENTATION
    live = implementation_sha256()
    if expected is not None and expected != live:
        raise RuntimeError("Code or configuration changed during fitting; refusing to stamp stale results")
    _PINNED_IMPLEMENTATION = live
    return live


def verified_implementation_sha256():
    live = implementation_sha256()
    if _PINNED_IMPLEMENTATION is not None and live != _PINNED_IMPLEMENTATION:
        raise RuntimeError("Code or configuration changed during fitting; restart to resume safely")
    return live


def manifest_fingerprint_for_write(resumed_from_saved_fit, previous_manifest, registry, source_root):
    if resumed_from_saved_fit:
        return (previous_manifest or {}).get("resume_fingerprint")
    return {"implementation_sha256": verified_implementation_sha256()}


def manifest_fingerprint_is_stale(previous_manifest, registry, source_root):
    if not previous_manifest:
        return False
    return previous_manifest.get("resume_fingerprint") != {"implementation_sha256": implementation_sha256()}
