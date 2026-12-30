"""Pure_static_block_length_v1: M2_hmm_static_v1 with its sensory readout
removed -- M2's fitted static prototypes plus its constant tied-hazard
three-state HMM, read out by probability matching and the
category-dependent lapse. The constant-hazard (``bh=0``) sibling of
Pure_dynamic_block_length_v1.
"""

from .analysis import (
    PURE_STATIC_BLOCK_LENGTH_PARAMETER_NAMES,
    build_pure_static_block_length_trial_predictions,
    fitted_parameter_summary,
    save_pure_static_block_length_analysis_outputs,
)
from .figures import (
    generate_pure_static_block_length_diagnostic_figures,
    generate_pure_static_block_length_identifiability_figure,
)
from .fit import (
    PureStaticBlockLengthFitRunResult,
    PureStaticBlockLengthMultiStartFitResult,
    fit_pure_static_block_length_all_initializations,
    fit_pure_static_block_length_single_initialization,
)
from .identifiability import (
    evaluate_pure_static_block_length_hazard_contrast_surface,
    profile_pure_static_block_length_hazard_contrast_surface,
)
from .initialization import (
    PureStaticBlockLengthInitializationSpec,
    validate_pure_static_block_length_initialization_table,
)
from .m0_style_figures import generate_pure_static_block_length_m0_style_figures
from .parameters import (
    PURE_STATIC_BLOCK_LENGTH_PARAMETER_ORDER,
    PureStaticBlockLengthParameters,
    decode_pure_static_block_length_raw_parameters,
    encode_pure_static_block_length_constrained_parameters,
)
from .pipeline import prepare_registered_pure_static_block_length_fit_data
from .recovery import (
    PureStaticBlockLengthRecoveryResult,
    iter_registered_pure_static_block_length_recovery_grid,
    run_pure_static_block_length_design_preserving_recovery,
)
from .registry import PureStaticBlockLengthRegistry, load_pure_static_block_length_model_registry
from .session import (
    PureStaticBlockLengthMouseObjectiveResult,
    PureStaticBlockLengthPredictions,
    PureStaticBlockLengthSessionEvaluation,
    PureStaticBlockLengthSessionTrials,
    evaluate_pure_static_block_length_mouse_objective,
    evaluate_pure_static_block_length_session,
    pure_static_block_length_session_trials_from_frame,
)
from .simulation import simulate_pure_static_block_length_choices

__all__ = [
    "PURE_STATIC_BLOCK_LENGTH_PARAMETER_ORDER",
    "PURE_STATIC_BLOCK_LENGTH_PARAMETER_NAMES",
    "PureStaticBlockLengthParameters",
    "decode_pure_static_block_length_raw_parameters",
    "encode_pure_static_block_length_constrained_parameters",
    "PureStaticBlockLengthRegistry",
    "load_pure_static_block_length_model_registry",
    "PureStaticBlockLengthInitializationSpec",
    "validate_pure_static_block_length_initialization_table",
    "prepare_registered_pure_static_block_length_fit_data",
    "PureStaticBlockLengthMouseObjectiveResult",
    "PureStaticBlockLengthPredictions",
    "PureStaticBlockLengthSessionEvaluation",
    "PureStaticBlockLengthSessionTrials",
    "evaluate_pure_static_block_length_mouse_objective",
    "evaluate_pure_static_block_length_session",
    "pure_static_block_length_session_trials_from_frame",
    "PureStaticBlockLengthFitRunResult",
    "PureStaticBlockLengthMultiStartFitResult",
    "fit_pure_static_block_length_all_initializations",
    "fit_pure_static_block_length_single_initialization",
    "simulate_pure_static_block_length_choices",
    "PureStaticBlockLengthRecoveryResult",
    "iter_registered_pure_static_block_length_recovery_grid",
    "run_pure_static_block_length_design_preserving_recovery",
    "build_pure_static_block_length_trial_predictions",
    "fitted_parameter_summary",
    "save_pure_static_block_length_analysis_outputs",
    "generate_pure_static_block_length_diagnostic_figures",
    "generate_pure_static_block_length_identifiability_figure",
    "generate_pure_static_block_length_m0_style_figures",
    "evaluate_pure_static_block_length_hazard_contrast_surface",
    "profile_pure_static_block_length_hazard_contrast_surface",
]
