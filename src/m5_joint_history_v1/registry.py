"""M5-only registry; validate compatibility without changing source registries."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from m0_sensory_v1.registry import load_model_registry
from m1_action_kernel_v1.registry import load_m1_action_kernel_model_registry
from m1_stimulus_kernel_v1.registry import load_m1_stimulus_kernel_model_registry
from m2_dynamic_block_length_v1.registry import load_m2_dynamic_block_length_model_registry

from . import MODEL_ID, FIXED_KAPPA_MODEL_ID
from .parameters import validate_kappa_mode
from .fit import FitSettings
from .model import ModelSettings

SOURCE_IDS = {"sensory": "M0_sensory_v1", "action": "M1_action_kernel_v1",
              "wsls": "M1_stimulus_kernel_v1", "dynamic": "M2_dynamic_block_length_v1"}
LOADERS = {"sensory": load_model_registry, "action": load_m1_action_kernel_model_registry,
           "wsls": load_m1_stimulus_kernel_model_registry,
           "dynamic": load_m2_dynamic_block_length_model_registry}


@dataclass(frozen=True)
class Registry:
    config_path: Path
    config_sha256: str
    sources: dict
    model_settings: ModelSettings
    fit_settings: FitSettings
    include_sensory_reference: bool
    unconverged_source_policy: str
    source_match_tolerance: float

    @property
    def model_id(self):
        return FIXED_KAPPA_MODEL_ID if self.model_settings.kappa_mode == "fixed_one" else MODEL_ID

    @property
    def sensory(self):
        return self.sources["sensory"]


def load_registry(path):
    """Require matched moments, splits, sensory policies and history resets."""
    path = Path(path).expanduser().resolve()
    config = json.loads(path.read_text())
    kappa_mode = config.get("kappa_mode", "free")
    validate_kappa_mode(kappa_mode)
    expected_id = FIXED_KAPPA_MODEL_ID if kappa_mode == "fixed_one" else MODEL_ID
    if config["model_id"] != expected_id or config["schema_version"] != "m5_v1":
        raise ValueError("Invalid M5 identity/schema")
    if config["workflow"] != "full_session_matched":
        raise ValueError("M5 supports the matched full-session workflow only")
    if set(config["source_registries"]) != set(SOURCE_IDS):
        raise ValueError("M5 requires exactly four source registries")
    sources = {name: LOADERS[name](path.parent / relative)
               for name, relative in config["source_registries"].items()}
    sensory = sources["sensory"]
    for name, source in sources.items():
        if source.model_id != SOURCE_IDS[name]:
            raise ValueError(f"Wrong source model for {name}")
        # Description strings differ historically even when every numerical
        # moment/support/count is identical. Compare the scientific contract.
        source_moments = source.task_moments.as_dict()
        sensory_moments = sensory.task_moments.as_dict()
        source_moments.pop("source")
        sensory_moments.pop("source")
        if source_moments != sensory_moments:
            raise ValueError(f"Source task moments differ: {name}")
        if source.split.assignment_sha256 != sensory.split.assignment_sha256:
            raise ValueError(f"Source chronological assignments differ: {name}")
        for attribute in ("precision", "duration_unit", "lapse_max", "parameter_epsilon",
                          "quadratic_tolerance", "discriminant_tolerance",
                          "log_probability_epsilon", "objective_weighting"):
            if getattr(source, attribute) != getattr(sensory, attribute):
                raise ValueError(f"Source {attribute} differs: {name}")
    if sensory.positive_root_only or sensory.objective_weighting != "pooled_trials":
        raise ValueError("M5 requires the full-region pooled-trial sensory contract")
    dynamic = sources["dynamic"]
    for name in ("action", "wsls"):
        if sources[name].initial_pi != 0.5:
            raise ValueError("Source history reset is not neutral")
        if sources[name].prior_probability_epsilon != dynamic.prior_probability_epsilon:
            raise ValueError("Source prior-logit numerical policies differ")
    settings = ModelSettings(
        lapse_max=sensory.lapse_max, parameter_epsilon=sensory.parameter_epsilon,
        prior_probability_epsilon=dynamic.prior_probability_epsilon,
        log_probability_epsilon=sensory.log_probability_epsilon,
        quadratic_tolerance=sensory.quadratic_tolerance,
        discriminant_tolerance=sensory.discriminant_tolerance,
        run_length_center=dynamic.run_length_center,
        maximum_run_length=dynamic.maximum_represented_run_length,
        first_long_probability=dynamic.first_long_probability, kappa_mode=kappa_mode)
    policy = config["unconverged_source_policy"]
    if policy not in {"flag_and_use", "reject"}:
        raise ValueError("Invalid unconverged source policy")
    if not isinstance(config["include_sensory_reference"], bool):
        raise ValueError("include_sensory_reference must be a boolean")
    tolerance = config["source_match_tolerance"]
    if not 0 < tolerance <= 1e-6:
        raise ValueError("Invalid source match tolerance")
    return Registry(path, sha256(path.read_bytes()).hexdigest(), sources, settings,
                    FitSettings(**config["fitting"]), config["include_sensory_reference"],
                    policy, tolerance)

