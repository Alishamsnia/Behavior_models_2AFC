"""Hold log(kappa) at 0 inside M0's own objective, without editing M0.

Every M0 optimizer step (Adam, L-BFGS, hybrid), every best-checkpoint
re-evaluation and every convergence gradient goes through
``m0_sensory_v1.model.fit._objective``. This module wraps that one function.
For a :class:`FixedKappaRegistry` only, the raw log(kappa) coordinate is
replaced by a constant 0 before M0's likelihood runs. That has two effects:

* the likelihood is M0's likelihood at kappa = 1, bit for bit;
* d(loss)/d(raw log kappa) is exactly 0, so Adam and L-BFGS never move the
  coordinate. It stays at its starting value, 0.

The stored value must already be exactly 0. Anything else raises, so a
misconfigured start cannot run silently. Other registries (M0, M1, M2) go
straight to the original function unchanged.
"""

from __future__ import annotations

import torch

from m0_sensory_v1.model import fit as _m0_fit

from .constants import KAPPA_INDEX, MODEL_ID
from .registry import FixedKappaRegistry

_HOOK_MARKER = "_m0_kappa_fixed_1_hook"


def pin_log_kappa(raw_parameters: torch.Tensor) -> torch.Tensor:
    """Return the raw vector with log(kappa) as a constant 0 and no gradient path."""

    if not isinstance(raw_parameters, torch.Tensor) or raw_parameters.shape[-1] != 5:
        raise ValueError("Expected raw M0 parameters with final dimension 5")
    stored = raw_parameters[..., KAPPA_INDEX].detach()
    if not bool(torch.all(stored == 0.0)):
        raise ValueError(
            "Fixed-kappa model received raw log(kappa) != 0; refusing to evaluate"
        )
    constant = torch.zeros_like(raw_parameters[..., KAPPA_INDEX:]).detach()
    return torch.cat((raw_parameters[..., :KAPPA_INDEX], constant), dim=-1)


def _make_hook(original):
    def fixed_kappa_objective(sessions, raw_parameters, registry, *, role):
        if isinstance(registry, FixedKappaRegistry):
            return original(sessions, pin_log_kappa(raw_parameters), registry, role=role)
        if getattr(registry, "model_id", None) == MODEL_ID:
            raise TypeError("Fixed-kappa model ID used without a FixedKappaRegistry")
        return original(sessions, raw_parameters, registry, role=role)

    setattr(fixed_kappa_objective, _HOOK_MARKER, True)
    fixed_kappa_objective.original = original
    return fixed_kappa_objective


def install_objective_hook() -> None:
    """Install the hook once per process (idempotent)."""

    current = _m0_fit._objective
    if getattr(current, _HOOK_MARKER, False):
        return
    _m0_fit._objective = _make_hook(current)


def objective_hook_installed() -> bool:
    return bool(getattr(_m0_fit._objective, _HOOK_MARKER, False))
