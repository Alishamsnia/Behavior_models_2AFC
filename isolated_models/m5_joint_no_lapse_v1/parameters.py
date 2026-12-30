"""Coordinates of the lapse-removed M5 variants.

The stored layout is the unchanged ten-slot full-M5 raw vector
``(w, s0, ell_short, ell_long, kappa, action_logit, wsls_logit, ah, delta0, bh)``.
A lapse is ``lapse_max * sigmoid(raw)``, so an exact zero lapse has no finite
raw value. A removed slot therefore stores the sentinel ``0.0`` and is never
read: :func:`decode` replaces the removed lapse by an exact constant zero.
The sentinel is required to be exactly ``0.0`` so a stray donor value can
never be silently ignored, and it is excluded from every optimizer block.

Never decode these checkpoints with the full-M5 ``decode``: it would read the
sentinel as a lapse of ``lapse_max / 2``.
"""

from dataclasses import replace

import torch

from m5_joint_history_v1.parameters import PARAMETER_ORDER, decode as full_decode

LAPSE_SLOTS = {"ell_short": 2, "ell_long": 3}
LAPSE_MODES = {
    "none": ("ell_short", "ell_long"),
    "no_short": ("ell_short",),
    "no_long": ("ell_long",),
}
REMOVED_RAW_SENTINEL = 0.0


def validate_lapse_mode(mode):
    if not isinstance(mode, str) or mode not in LAPSE_MODES:
        raise ValueError(f"lapse_mode must be one of {sorted(LAPSE_MODES)}")


def removed_lapses(mode):
    validate_lapse_mode(mode)
    return LAPSE_MODES[mode]


def removed_raw_indices(mode):
    return tuple(LAPSE_SLOTS[name] for name in removed_lapses(mode))


def free_raw_indices(mode):
    removed = removed_raw_indices(mode)
    return tuple(i for i in range(10) if i not in removed)


def free_parameter_order(mode):
    """Free scientific coordinates, including the two direct mixture weights."""
    removed = removed_lapses(mode)
    return tuple(name for name in PARAMETER_ORDER if name not in removed)


def removed_categories(mode):
    """Category codes (0 = short, 1 = long) whose prediction is exactly q."""
    return tuple({"ell_short": 0.0, "ell_long": 1.0}[name] for name in removed_lapses(mode))


def validate_raw(raw, mode):
    if not isinstance(raw, torch.Tensor) or raw.shape != (10,) or raw.dtype != torch.float64:
        raise ValueError("Lapse-removed M5 raw parameters must have shape (10,) and dtype float64")
    for index in removed_raw_indices(mode):
        if not bool(raw[index] == REMOVED_RAW_SENTINEL):
            raise ValueError(f"Removed lapse slot {index} must store exactly {REMOVED_RAW_SENTINEL}")


def decode(raw, mode, *, lapse_max=1.0, epsilon=1e-10):
    """Full-M5 decode, then the removed lapse(s) become an exact constant zero.

    The constant has no autograd path to the sentinel slot, so the removed
    coordinate receives no gradient and cannot influence the likelihood.
    """
    validate_raw(raw, mode)
    parameters = full_decode(raw, lapse_max=lapse_max, epsilon=epsilon)
    zero = raw.new_zeros(())
    common = replace(parameters.common, **{name: zero for name in removed_lapses(mode)})
    return replace(parameters, common=common)


def project_checkpoint(checkpoint, mode):
    """Drop the removed lapse(s) from a full-M5 checkpoint; keep every other value."""
    if checkpoint.kappa_mode != "free":
        raise ValueError("Lapse-removed M5 variants use a free kappa")
    raw = list(checkpoint.raw)
    for index in removed_raw_indices(mode):
        raw[index] = REMOVED_RAW_SENTINEL
    return replace(checkpoint, raw=tuple(raw))
