"""Design-preserving parameter and latent-trajectory recovery for
Pure_static_block_length_v1.

The registered generating conditions are M2_hmm_static_v1's own
(``scripts/run_m2_recovery.py``): biased hazard ``1/23`` (the inverse of the
observed median block duration) crossed with ``delta0`` in
``(0.1, log(4), 2.2)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import torch

from m0_sensory_v1.model.fit import LBFGSSettings

from .fit import PureStaticBlockLengthMultiStartFitResult, fit_pure_static_block_length_all_initializations
from .parameters import (
    decode_pure_static_block_length_raw_parameters,
    encode_pure_static_block_length_constrained_parameters,
)
from .session import PureStaticBlockLengthSessionTrials, evaluate_pure_static_block_length_session
from .simulation import simulate_pure_static_block_length_choices


PURE_STATIC_BLOCK_LENGTH_RECOVERY_HAZARD = 1.0 / 23.0
PURE_STATIC_BLOCK_LENGTH_RECOVERY_DELTA_GRID = (0.1, float(np.log(4.0)), 2.2)


@dataclass(frozen=True)
class PureStaticBlockLengthTrajectoryRecoveryMetrics:
    trial_count: int
    prior_long_rmse: float
    block_probability_rmse: float


@dataclass(frozen=True)
class PureStaticBlockLengthRecoveryResult:
    generating_parameters: tuple[float, ...]
    recovered_parameters: tuple[float, ...]
    parameter_errors: tuple[float, ...]
    generating_hazard: float
    recovered_hazard: float
    trajectory_metrics: PureStaticBlockLengthTrajectoryRecoveryMetrics
    winner_start_id: int
    multistart_result: PureStaticBlockLengthMultiStartFitResult


def iter_registered_pure_static_block_length_recovery_grid(
    base_common_parameters: Iterable[float],
) -> Iterator[torch.Tensor]:
    """Yield M2_hmm_static's registered recovery grid: hazard 1/23 x three delta0 values.

    ``base_common_parameters`` supplies the lapse pair ``(ell_short,ell_long)``
    (there is no sensory coordinate).
    """

    common = tuple(float(value) for value in base_common_parameters)
    if len(common) != 2:
        raise ValueError("Pure_static_block_length recovery grid requires ell_short,ell_long")
    ah = float(torch.logit(torch.tensor(PURE_STATIC_BLOCK_LENGTH_RECOVERY_HAZARD, dtype=torch.float64)))
    for delta0 in PURE_STATIC_BLOCK_LENGTH_RECOVERY_DELTA_GRID:
        yield torch.tensor((*common, ah, delta0), dtype=torch.float64)


def _trajectory_metrics(sessions, generated, recovered, registry):
    def evaluations(parameters):
        return tuple(evaluate_pure_static_block_length_session(
            session, parameters, registry.task_moments,
            first_long_probability=registry.first_long_probability,
        ) for session in sessions)

    left, right = evaluations(generated), evaluations(recovered)

    def concatenate(items, attribute):
        return torch.cat([getattr(item.predictions, attribute).detach().reshape(-1) for item in items]).cpu().numpy()

    def rmse(attribute):
        generated_value, recovered_value = concatenate(left, attribute), concatenate(right, attribute)
        return float(np.sqrt(np.mean((recovered_value - generated_value) ** 2)))

    return PureStaticBlockLengthTrajectoryRecoveryMetrics(
        trial_count=sum(item.duration_s.numel() for item in left),
        prior_long_rmse=rmse("prior_long"),
        block_probability_rmse=rmse("pre_choice_block_probability"),
    )


def run_pure_static_block_length_design_preserving_recovery(
    generating_parameters: torch.Tensor,
    training_templates: Iterable[PureStaticBlockLengthSessionTrials],
    validation_templates: Iterable[PureStaticBlockLengthSessionTrials],
    registry,
    *,
    random_seed: int,
    maximum_steps: int,
    output_directory: str | Path | None = None,
    parallel_workers: int = 8,
    cpu_threads_per_worker: int = 1,
) -> PureStaticBlockLengthRecoveryResult:
    """Simulate and recover all four pooled coordinates with eight starts."""

    if generating_parameters.shape != (4,):
        raise ValueError("Pure_static_block_length recovery generating_parameters must have shape (4,)")
    decoded = decode_pure_static_block_length_raw_parameters(
        encode_pure_static_block_length_constrained_parameters(
            generating_parameters, lapse_max=registry.lapse_max, epsilon=registry.parameter_epsilon
        ),
        lapse_max=registry.lapse_max, epsilon=registry.parameter_epsilon,
    )
    simulation_options = dict(moments=registry.task_moments, first_long_probability=registry.first_long_probability)
    training = simulate_pure_static_block_length_choices(training_templates, decoded, seed=random_seed, **simulation_options)
    validation = simulate_pure_static_block_length_choices(validation_templates, decoded, seed=random_seed + 1, **simulation_options)
    fit = fit_pure_static_block_length_all_initializations(
        training, validation, registry, optimizer_strategy="lbfgs",
        lbfgs_settings=LBFGSSettings(maximum_steps=maximum_steps),
        output_directory=output_directory, parallel_workers=parallel_workers,
        cpu_threads_per_worker=cpu_threads_per_worker,
    )
    if fit.winner_start_id is None:
        raise RuntimeError("No accepted converged Pure_static_block_length recovery start")
    winner = next(item for item in fit.runs if item.start_id == fit.winner_start_id)
    recovered_decoded = decode_pure_static_block_length_raw_parameters(
        torch.tensor(winner.best_raw_parameters, dtype=torch.float64),
        lapse_max=registry.lapse_max, epsilon=registry.parameter_epsilon,
    )
    generated = tuple(float(value) for value in generating_parameters)
    recovered = winner.best_constrained_parameters
    return PureStaticBlockLengthRecoveryResult(
        generating_parameters=generated, recovered_parameters=recovered,
        parameter_errors=tuple(r - g for r, g in zip(recovered, generated, strict=True)),
        generating_hazard=float(decoded.hazard), recovered_hazard=float(recovered_decoded.hazard),
        trajectory_metrics=_trajectory_metrics((*training, *validation), decoded, recovered_decoded, registry),
        winner_start_id=fit.winner_start_id, multistart_result=fit,
    )
