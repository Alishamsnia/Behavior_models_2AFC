"""M0 sensory model with the internal decision bias fixed at kappa = 1.

Importing this package installs the objective hook (see ``objective.py``).
Spawned workers import it automatically when they unpickle a
``FixedKappaRegistry``, so they always fit with kappa held at 1.
"""

from .constants import (
    BASE_MODEL_ID,
    FIXED_KAPPA,
    FREE_PARAMETER_ORDER,
    KAPPA_INDEX,
    KAPPA_MODE,
    MODEL_ID,
    PARAMETER_ORDER,
)
from .registry import FixedKappaRegistry, load_m0_kappa_fixed_registry
from .objective import install_objective_hook, objective_hook_installed, pin_log_kappa

install_objective_hook()

__all__ = [
    "BASE_MODEL_ID",
    "FIXED_KAPPA",
    "FREE_PARAMETER_ORDER",
    "KAPPA_INDEX",
    "KAPPA_MODE",
    "MODEL_ID",
    "PARAMETER_ORDER",
    "FixedKappaRegistry",
    "install_objective_hook",
    "load_m0_kappa_fixed_registry",
    "objective_hook_installed",
    "pin_log_kappa",
]
