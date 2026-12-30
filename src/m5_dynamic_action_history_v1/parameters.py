"""M5 internal coordinates and exact closed-interval mixture boundaries."""

from dataclasses import dataclass

import torch

from m0_sensory_v1.model.parameters import (
    DecodedParameters, decode_raw_parameters, encode_constrained_parameters,
)
from m2_dynamic_block_length_v1.parameters import (
    decode_m2_dynamic_block_length_raw_parameters,
    encode_m2_dynamic_block_length_constrained_parameters,
)

PARAMETER_ORDER = (
    "w", "s0", "ell_short", "ell_long", "kappa", "action_logit",
    "ah", "delta0", "bh", "weight_action",
)
BLOCK_INDICES = {"sensory": (0, 1, 2, 3, 4), "action": (5,),
                 "dynamic": (6, 7, 8)}


@dataclass(frozen=True)
class Parameters:
    """Decoded scientific parameters; learning logits follow M1 conventions."""

    common: DecodedParameters
    action_logit: torch.Tensor
    ah: torch.Tensor
    delta0: torch.Tensor
    bh: torch.Tensor

    @property
    def alpha_action(self):
        return torch.sigmoid(self.action_logit)

    def as_tensor(self):
        return torch.cat((self.common.as_tensor(), torch.stack((
            self.action_logit, self.ah, self.delta0, self.bh))))


def decode(raw: torch.Tensor, *, lapse_max=1.0, epsilon=1e-10) -> Parameters:
    r"""Decode nine float64 coordinates using unchanged M0/M2 transforms.

    .. math:: \alpha_A=\sigma(u_A).

    Inputs contain no observations. Sensory scales, prototype contrast and
    hazard slope use the existing positive transforms; alpha logits remain
    unconstrained. Exact absent-component boundaries belong to the weights.
    """
    if raw.shape != (9,) or raw.dtype != torch.float64:
        raise ValueError("M5 raw parameters must have shape (9,) and dtype float64")
    if not bool(torch.isfinite(raw).all()):
        raise FloatingPointError("Non-finite M5 raw parameters")
    dynamic = decode_m2_dynamic_block_length_raw_parameters(
        torch.cat((raw[:5], raw[6:])), lapse_max=lapse_max, epsilon=epsilon)
    result = Parameters(dynamic.common(), raw[5],
                        dynamic.ah, dynamic.delta0, dynamic.bh)
    if not bool(torch.isfinite(result.as_tensor()).all()):
        raise FloatingPointError("Non-finite decoded M5 parameters")
    if not bool(result.common.kappa > 0):
        raise FloatingPointError("M5 kappa underflowed to zero")
    return result


def encode(values: torch.Tensor, *, lapse_max=1.0, epsilon=1e-10):
    """Encode nine scientific coordinates, with alpha stored as logits."""
    if values.shape != (9,) or values.dtype != torch.float64:
        raise ValueError("M5 scientific parameters must have shape (9,) and dtype float64")
    if not bool(torch.isfinite(values).all()):
        raise ValueError("Non-finite scientific parameters")
    dynamic = encode_m2_dynamic_block_length_constrained_parameters(
        torch.cat((values[:5], values[6:])), lapse_max=lapse_max, epsilon=epsilon)
    return torch.cat((dynamic[:5], values[5:6], dynamic[5:]))


def validate_weights(weights):
    """One independent direct weight; dynamic has exactly its complement."""
    if weights.shape != (1,) or weights.dtype != torch.float64:
        raise ValueError("M5 pair weights must be one float64 direct coordinate")
    if not bool(torch.isfinite(weights).all()):
        raise ValueError("Non-finite M5 pair weight")
    if not bool(((weights >= 0) & (weights <= 1)).all()):
        raise ValueError("M5 pair action weight must lie in [0, 1]")


@dataclass(frozen=True)
class Checkpoint:
    """An indivisible full parameter combination, including reference mode.

    ``sensory_only`` is an explicit exact-neutral boundary used only when the
    user enables M0 as a protected reference. It is not an extra fitted weight.
    """

    raw: tuple[float, ...]
    weights: tuple[float]
    mode: str = "joint"

    def __post_init__(self):
        if self.mode not in {"joint", "sensory_only"}:
            raise ValueError("Unknown M5 checkpoint mode")
        decode(self.raw_tensor())
        validate_weights(self.weight_tensor())

    def raw_tensor(self):
        return torch.tensor(self.raw, dtype=torch.float64)

    def weight_tensor(self):
        return torch.tensor(self.weights, dtype=torch.float64)

    def as_dict(self):
        return {"raw": list(self.raw), "weights": list(self.weights), "mode": self.mode}

    @classmethod
    def from_dict(cls, data):
        return cls(tuple(data["raw"]), tuple(data["weights"]), data["mode"])
