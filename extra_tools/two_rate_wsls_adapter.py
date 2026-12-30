"""Subject data adapters and dispatch for the isolated two-rate WSLS family."""
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
for directory in ("src", "scripts", "extra_tools", "model_extensions"):
    sys.path.insert(0, str(REPO / directory))
# Import-time registration also reaches spawned workers. These adapters fall
# through to the original preparation for MC06/07/08.
import run_mc16_mc17 as legacy_adapter

MICE = ("MC06", "MC07", "MC08", "MC16", "MC17", "YH24LG")
KEY = "extended_wsls_two_rates"
MODELS = {KEY: ("extended_wsls_two_rates_v1", "run_extended_wsls_two_rates_sliding_window",
                "load_extended_wsls_two_rates_model_registry", True, "std")}
DATA = legacy_adapter.DATA

def registry_path(mouse, stem):
    if mouse not in MICE:
        raise ValueError(f"Unknown subject: {mouse}")
    suffix = "" if mouse == "MC08" else "_" + mouse.lower()
    return REPO / f"config/{stem}{suffix}.json"

def raw_root(mouse):
    if mouse not in MICE:
        raise ValueError(f"Unknown subject: {mouse}")
    name = f"SCHR_{mouse}" if mouse in ("MC06", "MC07", "MC08") else (mouse if mouse == "YH24LG" else f"{mouse}_SChR")
    return DATA / name
