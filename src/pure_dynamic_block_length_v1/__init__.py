"""Pure_dynamic_block_length_v1: M2_dynamic_block_length_v1 with its sensory
readout removed -- M2's fitted static prototypes plus a duration-dependent
(capped-tail HSMM) hazard, read out by probability matching and the
category-dependent lapse. Independent of ``m4_hsmm_delta_v1``.
"""

from .analysis import (
    PURE_DYNAMIC_BLOCK_LENGTH_PARAMETER_NAMES,
    build_pure_dynamic_block_length_hazard_curve,
    build_pure_dynamic_block_length_trial_predictions,
    save_pure_dynamic_block_length_analysis_outputs,
)
from .diagnostics import (
    PureDynamicBlockLengthHazardDurationSummary,
    build_pure_dynamic_block_length_implied_duration_distribution,
    evaluate_pure_dynamic_block_length_truncation_sensitivity,
    summarize_pure_dynamic_block_length_hazard_duration,
    summarize_pure_dynamic_block_length_prediction_diagnostics,
)
from .figures import (
    generate_pure_dynamic_block_length_diagnostic_figures,
    generate_pure_dynamic_block_length_duration_figures,
)
from .fit import (
    PureDynamicBlockLengthFitRunResult,
    PureDynamicBlockLengthMultiStartFitResult,
    fit_pure_dynamic_block_length_all_initializations,
    fit_pure_dynamic_block_length_single_initialization,
)
from .identifiability import (
    evaluate_pure_dynamic_block_length_dynamic_surface,
    profile_pure_dynamic_block_length_dynamic_surface,
)
from .initialization import (
    PureDynamicBlockLengthInitializationSpec,
    validate_pure_dynamic_block_length_initialization_table,
)
from .m0_style_figures import generate_pure_dynamic_block_length_m0_style_figures
from .parameters import (
    PURE_DYNAMIC_BLOCK_LENGTH_PARAMETER_ORDER,
    PureDynamicBlockLengthParameters,
    decode_pure_dynamic_block_length_raw_parameters,
    encode_pure_dynamic_block_length_constrained_parameters,
)
from .pipeline import prepare_registered_pure_dynamic_block_length_fit_data
from .recovery import (
    PureDynamicBlockLengthRecoveryResult,
    iter_registered_pure_dynamic_block_length_recovery_grid,
    run_pure_dynamic_block_length_design_preserving_recovery,
)
from .registry import PureDynamicBlockLengthRegistry, load_pure_dynamic_block_length_model_registry
from .session import (
    PureDynamicBlockLengthMouseObjectiveResult,
    PureDynamicBlockLengthPredictions,
    PureDynamicBlockLengthSessionEvaluation,
    PureDynamicBlockLengthSessionTrials,
    evaluate_pure_dynamic_block_length_mouse_objective,
    evaluate_pure_dynamic_block_length_session,
    pure_dynamic_block_length_session_trials_from_frame,
)
from .simulation import simulate_pure_dynamic_block_length_choices

__all__ = [
    "PURE_DYNAMIC_BLOCK_LENGTH_PARAMETER_ORDER",
    "PURE_DYNAMIC_BLOCK_LENGTH_PARAMETER_NAMES",
    "PureDynamicBlockLengthParameters",
    "decode_pure_dynamic_block_length_raw_parameters",
    "encode_pure_dynamic_block_length_constrained_parameters",
    "PureDynamicBlockLengthRegistry",
    "load_pure_dynamic_block_length_model_registry",
    "PureDynamicBlockLengthInitializationSpec",
    "validate_pure_dynamic_block_length_initialization_table",
    "prepare_registered_pure_dynamic_block_length_fit_data",
    "PureDynamicBlockLengthMouseObjectiveResult",
    "PureDynamicBlockLengthPredictions",
    "PureDynamicBlockLengthSessionEvaluation",
    "PureDynamicBlockLengthSessionTrials",
    "evaluate_pure_dynamic_block_length_mouse_objective",
    "evaluate_pure_dynamic_block_length_session",
    "pure_dynamic_block_length_session_trials_from_frame",
    "PureDynamicBlockLengthFitRunResult",
    "PureDynamicBlockLengthMultiStartFitResult",
    "fit_pure_dynamic_block_length_all_initializations",
    "fit_pure_dynamic_block_length_single_initialization",
    "simulate_pure_dynamic_block_length_choices",
    "PureDynamicBlockLengthRecoveryResult",
    "iter_registered_pure_dynamic_block_length_recovery_grid",
    "run_pure_dynamic_block_length_design_preserving_recovery",
    "build_pure_dynamic_block_length_hazard_curve",
    "build_pure_dynamic_block_length_trial_predictions",
    "save_pure_dynamic_block_length_analysis_outputs",
    "PureDynamicBlockLengthHazardDurationSummary",
    "build_pure_dynamic_block_length_implied_duration_distribution",
    "evaluate_pure_dynamic_block_length_truncation_sensitivity",
    "summarize_pure_dynamic_block_length_hazard_duration",
    "summarize_pure_dynamic_block_length_prediction_diagnostics",
    "generate_pure_dynamic_block_length_diagnostic_figures",
    "generate_pure_dynamic_block_length_duration_figures",
    "generate_pure_dynamic_block_length_m0_style_figures",
    "evaluate_pure_dynamic_block_length_dynamic_surface",
    "profile_pure_dynamic_block_length_dynamic_surface",
]
