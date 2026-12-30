"""Pure-M5 registry; validate its three source contracts without editing them."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import torch

from extended_action_v1.registry import load_extended_action_model_registry
from extended_wsls_v1.registry import load_extended_wsls_model_registry
from pure_dynamic_block_length_v1.registry import load_pure_dynamic_block_length_model_registry

from . import MODEL_ID
from .fit import FitSettings
from .model import ModelSettings

SOURCE_IDS = {"action": "Extended_action_v1", "wsls": "Extended_WSLS_v1",
              "dynamic": "Pure_dynamic_block_length_v1"}
LOADERS = {"action": load_extended_action_model_registry,
           "wsls": load_extended_wsls_model_registry,
           "dynamic": load_pure_dynamic_block_length_model_registry}


@dataclass(frozen=True)
class Registry:
    config_path: Path
    config_sha256: str
    sources: dict
    model_settings: ModelSettings
    fit_settings: FitSettings
    unconverged_source_policy: str
    source_match_tolerance: float

    @property
    def model_id(self):
        return MODEL_ID

    @property
    def data_registry(self):
        """The action source supplies the shared assignments/data contract."""
        return self.sources["action"]


def load_registry(path):
    path = Path(path).expanduser().resolve()
    config = json.loads(path.read_text())
    if config["model_id"] != MODEL_ID or config["schema_version"] != "m5_pure_v1":
        raise ValueError("Invalid pure M5 identity/schema")
    if config["workflow"] != "full_session_matched":
        raise ValueError("Pure M5 supports the matched full-session workflow only")
    if set(config["source_registries"]) != set(SOURCE_IDS):
        raise ValueError("Pure M5 requires exactly three pure source registries")
    sources = {name: LOADERS[name](path.parent/relative)
               for name, relative in config["source_registries"].items()}
    common = sources["action"]
    for name, source in sources.items():
        if source.model_id != SOURCE_IDS[name]:
            raise ValueError(f"Wrong source model for {name}")
        source_moments, common_moments = source.task_moments.as_dict(), common.task_moments.as_dict()
        source_moments.pop("source")
        common_moments.pop("source")
        if source_moments != common_moments:
            raise ValueError(f"Source task moments differ: {name}")
        if source.split.assignment_sha256 != common.split.assignment_sha256:
            raise ValueError(f"Source chronological assignments differ: {name}")
        for attribute in ("precision", "duration_unit", "lapse_max", "parameter_epsilon",
                          "log_probability_epsilon", "objective_weighting", "session_policy"):
            if getattr(source, attribute) != getattr(common, attribute):
                raise ValueError(f"Source {attribute} differs: {name}")
    if common.precision != torch.float64 or common.objective_weighting != "pooled_trials":
        raise ValueError("Pure M5 requires the float64 pooled-trial contract")
    for name in ("action", "wsls"):
        if sources[name].initial_pi != 0.5:
            raise ValueError("Source history reset is not neutral")
    dynamic = sources["dynamic"]
    if dynamic.neutral_hazard_scale != 0.5 or dynamic.first_long_probability != 0.5:
        raise ValueError("Source dynamic routing differs from M5")
    settings = ModelSettings(
        lapse_max=common.lapse_max, parameter_epsilon=common.parameter_epsilon,
        log_probability_epsilon=common.log_probability_epsilon,
        run_length_center=dynamic.run_length_center,
        maximum_run_length=dynamic.maximum_represented_run_length,
        first_long_probability=dynamic.first_long_probability)
    policy = config["unconverged_source_policy"]
    if policy not in {"flag_and_use", "reject"}:
        raise ValueError("Invalid unconverged source policy")
    tolerance = config["source_match_tolerance"]
    if not 0 < tolerance <= 1e-6:
        raise ValueError("Invalid source match tolerance")
    return Registry(path, sha256(path.read_bytes()).hexdigest(), sources, settings,
                    FitSettings(**config["fitting"]), policy, tolerance)
