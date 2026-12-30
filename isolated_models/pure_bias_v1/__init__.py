"""Pure_bias_v1: no sensory evidence, no history; internal bias kappa plus lapses.

    q   = sigmoid(logit(0.5) - log kappa) = 1 / (1 + kappa)     (every trial)
    p_t = (1 - eps_t) * q + eps_t / 2,  eps_t = ell_long if C_t = long else ell_short
"""

from .analysis import evaluate_pure_bias_split_metrics
from .fit import (
    PureBiasEpochRecord,
    PureBiasFitRunResult,
    PureBiasMultiStartFitResult,
    fit_pure_bias_all_initializations,
    fit_pure_bias_single_initialization,
)
from .initialization import PureBiasInitializationSpec, validate_pure_bias_initialization_table
from .parameters import (
    PURE_BIAS_PARAMETER_ORDER,
    PureBiasDecodedParameters,
    decode_pure_bias_raw_parameters,
    encode_pure_bias_constrained_parameters,
)
from .pipeline import PureBiasPreparedFitData, prepare_registered_pure_bias_fit_data
from .registry import PureBiasRegistry, load_pure_bias_model_registry
from .session import (
    M1SessionTrials,
    PureBiasMouseObjectiveResult,
    PureBiasSessionEvaluation,
    evaluate_pure_bias_mouse_objective,
    evaluate_pure_bias_session,
    m1_session_trials_from_frame,
)

__all__ = [
    "PURE_BIAS_PARAMETER_ORDER",
    "decode_pure_bias_raw_parameters",
    "encode_pure_bias_constrained_parameters",
    "PureBiasDecodedParameters",
    "M1SessionTrials",
    "m1_session_trials_from_frame",
    "PureBiasMouseObjectiveResult",
    "PureBiasSessionEvaluation",
    "evaluate_pure_bias_mouse_objective",
    "evaluate_pure_bias_session",
    "PureBiasRegistry",
    "load_pure_bias_model_registry",
    "PureBiasPreparedFitData",
    "prepare_registered_pure_bias_fit_data",
    "PureBiasInitializationSpec",
    "validate_pure_bias_initialization_table",
    "PureBiasEpochRecord",
    "PureBiasFitRunResult",
    "PureBiasMultiStartFitResult",
    "fit_pure_bias_all_initializations",
    "fit_pure_bias_single_initialization",
    "evaluate_pure_bias_split_metrics",
]
