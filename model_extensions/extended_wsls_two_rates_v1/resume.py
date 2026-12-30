"""Strict provenance for the new family, without changing legacy fingerprints."""
from hashlib import sha256
from pathlib import Path
from _resume_staleness import result_registry_is_stale, source_code_sha256

REPO = Path(__file__).resolve().parents[2]

def implementation_sha256():
    digest = sha256(source_code_sha256(REPO / "src").encode())
    files = list((REPO / "model_extensions").rglob("*.py"))
    files += [REPO / "scripts/run_extended_wsls_two_rates_sliding_window.py",
              REPO / "extra_tools/flat_start_pool_two_rate_wsls.py",
              REPO / "extra_tools/two_rate_wsls_adapter.py",
              REPO / "extra_tools/run_mc16_mc17.py",
              REPO / "extra_tools/run_yh24lg_expanded.py",
              REPO / "extra_tools/run_yh24lg_m0.py",
              REPO / "scripts/_resume_staleness.py"]
    # Include inherited and referenced registries/splits, not just leaf configuration.
    files += list((REPO / "config").rglob("*.json"))
    files += list((REPO / "config/splits").glob("*.csv"))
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
