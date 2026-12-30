"""Registry: one small config per (variant, mouse) pointing at the full-M5 config.

The full-M5 registry of the same mouse is loaded with the unchanged loader, so
the donor sources, task moments, splits, numerical settings and fitting
budgets are exactly those of the full model. Only ``lapse_mode`` is added.
"""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path

from m5_joint_history_v1 import MODEL_ID as FULL_MODEL_ID
from m5_joint_history_v1.registry import load_registry as load_full_registry

from . import BASE_MODEL_ID, MODEL_IDS, SCHEMA_VERSION
from .model import ModelSettings
from .parameters import validate_lapse_mode

CONFIG_KEYS = {"model_id", "schema_version", "lapse_mode", "base_registry", "description"}


@dataclass(frozen=True)
class Registry:
    config_path: Path
    config_sha256: str
    lapse_mode: str
    base: object
    model_settings: ModelSettings

    @property
    def model_id(self):
        return MODEL_IDS[self.lapse_mode]

    # Forwarded unchanged from the full-M5 registry (read by the shared
    # source loader and the runner).
    @property
    def sources(self):
        return self.base.sources

    @property
    def sensory(self):
        return self.base.sensory

    @property
    def fit_settings(self):
        return self.base.fit_settings

    @property
    def unconverged_source_policy(self):
        return self.base.unconverged_source_policy

    @property
    def source_match_tolerance(self):
        return self.base.source_match_tolerance


def load_registry(path):
    path = Path(path).expanduser().resolve()
    config = json.loads(path.read_text())
    if set(config) != CONFIG_KEYS:
        raise ValueError(f"Lapse-removed M5 config keys must be exactly {sorted(CONFIG_KEYS)}")
    lapse_mode = config["lapse_mode"]
    validate_lapse_mode(lapse_mode)
    if config["schema_version"] != SCHEMA_VERSION or config["model_id"] != MODEL_IDS[lapse_mode]:
        raise ValueError("Invalid lapse-removed M5 identity/schema")
    base = load_full_registry(path.parent / config["base_registry"])
    if FULL_MODEL_ID != BASE_MODEL_ID or base.model_id != BASE_MODEL_ID:
        raise ValueError("base_registry must be the free-kappa full M5 joint model")
    if base.model_settings.kappa_mode != "free":
        raise ValueError("base_registry must use a free kappa")
    settings = ModelSettings(**asdict(base.model_settings), lapse_mode=lapse_mode)
    digest = sha256(json.dumps({"config": sha256(path.read_bytes()).hexdigest(),
                                "base_registry": base.config_sha256}, sort_keys=True).encode()).hexdigest()
    return Registry(path, digest, lapse_mode, base, settings)
