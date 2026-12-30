"""Typed registry for Pure_static_block_length_v1.

Uses exactly the same architecture as ``pure_dynamic_block_length_v1/registry.py``
(its no-sensory sibling): genuinely shared fields are proxied from the real
M2_hmm_static_v1 registry object (``load_m2_model_registry``, unmodified)
via read-only forwarding properties, and subject overlays swap only that
checksummed M2 source.

The scientific contract that M2_hmm_static_v1 defines for the shared
coordinates is enforced at load time rather than merely copied: every start
must equal its M2 source row with ``w,s0,kappa`` dropped, the convergence
contract (tolerances, windows, and the seven required checks) must equal
M2's own, and the winner criterion, near-equal tolerance, ridge threshold,
and distance scales must equal M2's own for the four shared coordinates.

The sensory fields M2 also carries (quadratic/discriminant tolerances, the
prior-probability epsilon) are still forwarded for interface parity, but no
evaluator of this model reads them: there is no sensory readout.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from m0_sensory_v1.m2_registry import M2StaticRegistry, load_m2_model_registry
from m0_sensory_v1.registry import ConvergenceRegistry, MetricsRegistry

from .initialization import (
    PureStaticBlockLengthInitializationSpec,
    validate_pure_static_block_length_initialization_table,
)
from .parameters import PURE_STATIC_BLOCK_LENGTH_PARAMETER_ORDER


@dataclass(frozen=True)
class PureStaticBlockLengthFittingRegistry:
    """Own (not proxied) L-BFGS/hybrid defaults, identical in shape and value to Pure_dynamic_block_length's."""

    lbfgs_maximum_steps: int
    lbfgs_learning_rate: float
    lbfgs_history_size: int
    lbfgs_maximum_evaluations_per_step: int
    lbfgs_tolerance_grad: float
    lbfgs_tolerance_change: float
    lbfgs_line_search_fn: str
    optional_adam_warmup_steps: int
    optional_adam_learning_rate: float


@dataclass(frozen=True)
class PureStaticBlockLengthMultiStartRegistry:
    winner_criterion: str
    near_equal_training_nll_tolerance: float
    identifiability_parameter_distance_threshold: float
    parameter_distance_scale: tuple[float, ...]
    additional_starts_policy: str
    result_schema_version: str


@dataclass(frozen=True)
class PureStaticBlockLengthRegistry:
    """Pure_static_block_length's own contract plus the immutable M2 source contract."""

    model_id: str
    scientific_alias: str
    registry_schema_version: str
    software_version: str
    implemented_scope: str
    parameter_order: tuple[str, ...]
    session_policy: str
    source_m2_registry: M2StaticRegistry
    initializations: tuple[PureStaticBlockLengthInitializationSpec, ...]
    initialization_table_version: str
    initialization_table_path: Path
    initialization_table_sha256: str
    source_m2_table_path: Path
    convergence: ConvergenceRegistry
    fitting: PureStaticBlockLengthFittingRegistry
    multi_start_selection: PureStaticBlockLengthMultiStartRegistry
    metrics: MetricsRegistry
    config_path: Path

    @property
    def precision(self): return self.source_m2_registry.precision
    @property
    def duration_unit(self): return self.source_m2_registry.duration_unit
    @property
    def lapse_max(self): return self.source_m2_registry.lapse_max
    @property
    def objective_weighting(self): return self.source_m2_registry.objective_weighting
    @property
    def parameter_epsilon(self): return self.source_m2_registry.parameter_epsilon
    @property
    def quadratic_tolerance(self): return self.source_m2_registry.quadratic_tolerance
    @property
    def discriminant_tolerance(self): return self.source_m2_registry.discriminant_tolerance
    @property
    def prior_probability_epsilon(self): return self.source_m2_registry.prior_probability_epsilon
    @property
    def log_probability_epsilon(self): return self.source_m2_registry.log_probability_epsilon
    @property
    def state_order(self): return self.source_m2_registry.state_order
    @property
    def prototype_parameterization(self): return self.source_m2_registry.prototype_parameterization
    @property
    def first_long_probability(self): return self.source_m2_registry.first_long_probability
    @property
    def neutral_hazard_scale(self): return self.source_m2_registry.neutral_hazard_scale
    @property
    def task_moments(self): return self.source_m2_registry.task_moments
    @property
    def split(self): return self.source_m2_registry.split
    @property
    def optimizer(self): return self.source_m2_registry.optimizer
    @property
    def scheduler(self): return self.source_m2_registry.scheduler
    @property
    def seeds(self): return self.source_m2_registry.seeds


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return value


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if key == "extends":
            continue
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def _read_config(path: Path, seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        raise ValueError("Circular Pure_static_block_length registry inheritance")
    value = _read(path)
    parent = value.get("extends")
    if parent is None:
        return value
    if not isinstance(parent, str) or Path(parent).name != parent:
        raise ValueError("Pure_static_block_length extends must name a sibling registry")
    return _merge(_read_config(path.parent / parent, (*seen, path)), value)


def _artifact(root: Path, relative: str, expected: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Registered Pure_static_block_length artifact is missing: {path}")
    observed = sha256(path.read_bytes()).hexdigest()
    if observed != expected:
        raise ValueError(
            f"Pure_static_block_length artifact checksum mismatch: expected {expected}, observed {observed}"
        )
    return path


def load_pure_static_block_length_model_registry(
    path: str | Path | None = None,
) -> PureStaticBlockLengthRegistry:
    r"""Load and validate Pure_static_block_length's complete software contract.

    Purpose
    -------
    Provide one immutable source of truth for the no-sensory model: M2's
    fitted static prototypes and constant tied hazard read out by probability
    matching and the category-dependent lapse, proxying only genuinely shared
    fields from the real M2_hmm_static_v1 registry.

    Mathematical definition
    -----------------------
    .. math::

       \theta(\delta_0)=(0.5,\sigma(-\delta_0),\sigma(\delta_0)),\qquad
       h_B=\sigma(a_h),\quad h_N=h_B/2.

    Parameter interpretation
    ------------------------
    ``source_m2_registry`` supplies every genuinely shared field (task
    moments, split, optimizer, scheduler, seeds, epsilons); this registry
    declares its own ``parameter_order``, initializations, readout, and
    fitting defaults, and verifies its convergence and multistart contracts
    against M2's.

    Input units and shapes
    ----------------------
    ``path`` names a base or one-level subject-overlay JSON registry.

    Returned quantities and shapes
    ------------------------------
    Returns a frozen registry with eight starts and a proxied task/split
    contract.

    Constraints
    -----------
    Identity, parameter order, HMM contract, checksums, and starts are
    validated before use; every start must preserve its M2_hmm_static source
    row exactly (sensory coordinates dropped).

    Numerical stability
    -------------------
    Every start is decoded at load time and checked for finiteness.

    Causal restrictions
    -------------------
    Registry loading opens configuration and split assignments, never behavior.

    Important edge cases
    --------------------
    Altered frozen artifacts, nested overlays, a mismatched M2 source row, or
    any convergence/multistart value differing from M2's raise.

    Related tests
    -------------
    ``test_registry_preserves_parent_starts_minus_sensory`` and
    ``test_registry_matches_parent_contract``.
    """

    config_path = (
        Path(__file__).resolve().parents[2] / "config" / "pure_static_block_length_v1.json"
        if path is None else Path(path).expanduser().resolve()
    )
    if not config_path.is_file():
        raise FileNotFoundError(f"Pure_static_block_length registry does not exist: {config_path}")
    config = _read_config(config_path)
    if config.get("model_id") != "Pure_static_block_length_v1":
        raise ValueError("Pure_static_block_length registry model_id is invalid")
    order = tuple(config.get("parameter_order", ()))
    if order != PURE_STATIC_BLOCK_LENGTH_PARAMETER_ORDER:
        raise ValueError(
            "Pure_static_block_length parameter order must be M2_hmm_static's "
            "order with the sensory w, s0, kappa removed"
        )

    root = config_path.parent.parent
    source_reference = config["source_m2_registry"]
    if not isinstance(source_reference, dict):
        raise TypeError("Pure_static_block_length source_m2_registry must be a checksummed artifact reference")
    source_path = _artifact(root, str(source_reference["file"]), str(source_reference["sha256"]))
    source = load_m2_model_registry(source_path)
    if source.model_id != "M2_hmm_static_v1":
        raise ValueError("Pure_static_block_length source registry must be M2_hmm_static_v1")
    source_index = {name: index for index, name in enumerate(source.parameter_order)}
    if any(name not in source_index for name in order):
        raise ValueError("Every Pure_static_block_length coordinate must exist in M2_hmm_static")

    hmm = config["hmm"]
    if tuple(hmm.get("state_order", ())) != tuple(source.state_order):
        raise ValueError("Pure_static_block_length state order must equal M2_hmm_static's")
    if float(hmm.get("neutral_hazard_scale", -1.0)) != float(source.neutral_hazard_scale) or float(source.neutral_hazard_scale) != 0.5:
        raise ValueError("Pure_static_block_length neutral hazard must be fixed at half the biased hazard, as in M2")
    if hmm.get("neutral_reentry") is not False:
        raise ValueError("Pure_static_block_length must never re-enter the neutral state")
    if hmm.get("biased_switch_rule") != "S_to_L_and_L_to_S_only":
        raise ValueError("Pure_static_block_length biased switches must be S<->L only")
    if hmm.get("within_trial_order") != "predict_then_emission_update_then_transition":
        raise ValueError("Pure_static_block_length must predict, then update, then transition")
    if hmm.get("true_block_predictive_input") is not False or hmm.get("true_run_length_predictive_input") is not False:
        raise ValueError("True block/run length cannot enter Pure_static_block_length predictions")
    if hmm.get("prototype_learning") is not False:
        raise ValueError("Pure_static_block_length prototypes must remain static (no learning)")
    readout = config["readout"]
    if readout.get("sensory_readout") != "none":
        raise ValueError("Pure_static_block_length must have no sensory readout")
    if readout.get("choice_rule") != "probability_matching_non_lapse_probability_equals_pre_choice_prior_long":
        raise ValueError("Pure_static_block_length choice rule must be probability matching")
    if readout.get("duration_read") is not False:
        raise ValueError("Pure_static_block_length must never read duration")

    reference = config["initialization_table"]
    table_path = _artifact(root, reference["file"], reference["sha256"])
    table = _read(table_path)
    if table.get("table_version") != reference["version"] or table.get("frozen") is not True:
        raise ValueError("Pure_static_block_length initialization version/frozen flag is invalid")
    starts = validate_pure_static_block_length_initialization_table(
        (PureStaticBlockLengthInitializationSpec(**item) for item in table["starts"]),
        lapse_max=source.lapse_max,
        expected_count=int(reference["count"]),
    )
    parent_reference = table["m2_source"]
    parent_table_path = _artifact(root, parent_reference["file"], parent_reference["sha256"])
    if parent_table_path != source.initialization_table_path.resolve():
        raise ValueError("Pure_static_block_length starts must derive from the source M2 registry's own start table")
    parent_table = _read(parent_table_path)
    if parent_table.get("table_version") != parent_reference["table_version"]:
        raise ValueError("Pure_static_block_length source M2_hmm_static table version mismatch")
    parent_by_id = {int(item["start_id"]): item for item in parent_table["starts"]}
    for start in starts:
        source_row = parent_by_id[start.source_m2_start_id]
        if tuple(getattr(start, name) for name in order) != tuple(float(source_row[name]) for name in order):
            raise ValueError(
                "Every Pure_static_block_length start must preserve its M2_hmm_static source row exactly"
            )

    convergence_config = config["convergence"]
    convergence = ConvergenceRegistry(
        maximum_epochs=int(convergence_config["maximum_epochs"]),
        minimum_learning_rate=float(convergence_config["minimum_learning_rate"]),
        gradient_norm_tolerance=float(convergence_config["gradient_norm_tolerance"]),
        meaningful_improvement_tolerance=float(convergence_config["meaningful_improvement_tolerance"]),
        no_improvement_patience_epochs=int(convergence_config["no_improvement_patience_epochs"]),
        stable_training_window_epochs=int(convergence_config["stable_training_window_epochs"]),
        required_checks=tuple(convergence_config["required_checks"]),
        note=str(convergence_config["note"]),
    )
    for name in (
        "maximum_epochs", "minimum_learning_rate", "gradient_norm_tolerance",
        "meaningful_improvement_tolerance", "no_improvement_patience_epochs",
        "stable_training_window_epochs", "required_checks",
    ):
        if getattr(convergence, name) != getattr(source.convergence, name):
            raise ValueError(f"Pure_static_block_length convergence {name} must equal M2_hmm_static's")

    multi = config["multi_start_selection"]
    scale = tuple(float(value) for value in multi["parameter_distance_scale"])
    if len(scale) != len(order) or any(value <= 0.0 for value in scale):
        raise ValueError("Pure_static_block_length parameter-distance scale requires four positive values")
    parent_scale = tuple(
        float(source.multi_start_selection.parameter_distance_scale[source_index[name]]) for name in order
    )
    if scale != parent_scale:
        raise ValueError("Pure_static_block_length distance scales must equal M2_hmm_static's for the shared coordinates")
    multi_start = PureStaticBlockLengthMultiStartRegistry(
        winner_criterion=str(multi["winner_criterion"]),
        near_equal_training_nll_tolerance=float(multi["near_equal_training_nll_tolerance"]),
        identifiability_parameter_distance_threshold=float(multi["identifiability_parameter_distance_threshold"]),
        parameter_distance_scale=scale,
        additional_starts_policy=str(multi["additional_starts_policy"]),
        result_schema_version=str(multi["result_schema_version"]),
    )
    for name in (
        "winner_criterion", "near_equal_training_nll_tolerance",
        "identifiability_parameter_distance_threshold", "additional_starts_policy",
    ):
        if getattr(multi_start, name) != getattr(source.multi_start_selection, name):
            raise ValueError(f"Pure_static_block_length multistart {name} must equal M2_hmm_static's")

    fitting_config = config["fitting"]
    if fitting_config["lbfgs_line_search_fn"] != "strong_wolfe":
        raise ValueError("Pure_static_block_length L-BFGS must use strong_wolfe line search")
    if int(fitting_config["lbfgs_maximum_steps"]) <= 0:
        raise ValueError("Pure_static_block_length L-BFGS maximum_steps must be positive")

    metrics_config = config["metrics"]
    inherited_metrics = source.metrics
    return PureStaticBlockLengthRegistry(
        model_id="Pure_static_block_length_v1",
        scientific_alias=str(config["scientific_alias"]),
        registry_schema_version=str(config["registry_schema_version"]),
        software_version=str(config["software_version"]),
        implemented_scope=str(config["implemented_scope"]),
        parameter_order=order,
        session_policy=str(config["session_policy"]),
        source_m2_registry=source,
        initializations=starts,
        initialization_table_version=str(table["table_version"]),
        initialization_table_path=table_path,
        initialization_table_sha256=str(reference["sha256"]),
        source_m2_table_path=parent_table_path,
        convergence=convergence,
        fitting=PureStaticBlockLengthFittingRegistry(
            lbfgs_maximum_steps=int(fitting_config["lbfgs_maximum_steps"]),
            lbfgs_learning_rate=float(fitting_config["lbfgs_learning_rate"]),
            lbfgs_history_size=int(fitting_config["lbfgs_history_size"]),
            lbfgs_maximum_evaluations_per_step=int(fitting_config["lbfgs_maximum_evaluations_per_step"]),
            lbfgs_tolerance_grad=float(fitting_config["lbfgs_tolerance_grad"]),
            lbfgs_tolerance_change=float(fitting_config["lbfgs_tolerance_change"]),
            lbfgs_line_search_fn=str(fitting_config["lbfgs_line_search_fn"]),
            optional_adam_warmup_steps=int(fitting_config["optional_adam_warmup_steps"]),
            optional_adam_learning_rate=float(fitting_config["optional_adam_learning_rate"]),
        ),
        multi_start_selection=multi_start,
        metrics=MetricsRegistry(
            primary=tuple(metrics_config["primary"]),
            secondary=tuple(metrics_config.get("secondary", inherited_metrics.secondary)),
            diagnostics=tuple(metrics_config["diagnostics"]),
            calibration_bins=int(metrics_config.get("calibration_bins", inherited_metrics.calibration_bins)),
            psychometric_duration_decimals=int(metrics_config.get(
                "psychometric_duration_decimals", inherited_metrics.psychometric_duration_decimals,
            )),
            classification_threshold=float(metrics_config.get(
                "classification_threshold", inherited_metrics.classification_threshold,
            )),
        ),
        config_path=config_path,
    )
