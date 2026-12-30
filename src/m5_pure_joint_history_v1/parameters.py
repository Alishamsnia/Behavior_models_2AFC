"""Seven raw coordinates and two closed-simplex weights; no sensory parameters."""

from dataclasses import dataclass

import torch

from pure_dynamic_block_length_v1.parameters import (
    decode_pure_dynamic_block_length_raw_parameters,
    encode_pure_dynamic_block_length_constrained_parameters,
)
from m5_joint_history_v1.parameters import validate_weights

PARAMETER_ORDER = (
    "ell_short", "ell_long", "action_logit", "wsls_logit", "ah", "delta0", "bh",
    "weight_action", "weight_wsls",
)
BLOCK_INDICES = {"lapse": (0, 1), "action": (2,), "wsls": (3,), "dynamic": (4, 5, 6)}


@dataclass(frozen=True)
class Parameters:
    ell_short: torch.Tensor
    ell_long: torch.Tensor
    action_logit: torch.Tensor
    wsls_logit: torch.Tensor
    ah: torch.Tensor
    delta0: torch.Tensor
    bh: torch.Tensor

    @property
    def alpha_action(self):
        return torch.sigmoid(self.action_logit)

    @property
    def alpha_wsls(self):
        return torch.sigmoid(self.wsls_logit)

    def as_tensor(self):
        return torch.stack((self.ell_short, self.ell_long, self.action_logit,
                            self.wsls_logit, self.ah, self.delta0, self.bh))


def decode(raw, *, lapse_max=1.0, epsilon=1e-10):
    """Reuse the pure dynamic source's exact lapse and positive transforms."""
    if raw.shape != (7,) or raw.dtype != torch.float64:
        raise ValueError("Pure M5 raw parameters must have shape (7,) and dtype float64")
    if not bool(torch.isfinite(raw).all()):
        raise FloatingPointError("Non-finite pure M5 raw parameters")
    dynamic = decode_pure_dynamic_block_length_raw_parameters(
        torch.cat((raw[:2], raw[4:])), lapse_max=lapse_max, epsilon=epsilon)
    result = Parameters(dynamic.ell_short, dynamic.ell_long, raw[2], raw[3],
                        dynamic.ah, dynamic.delta0, dynamic.bh)
    if not bool(torch.isfinite(result.as_tensor()).all()):
        raise FloatingPointError("Non-finite decoded pure M5 parameters")
    return result


def encode(values, *, lapse_max=1.0, epsilon=1e-10):
    if values.shape != (7,) or values.dtype != torch.float64:
        raise ValueError("Pure M5 scientific parameters must have shape (7,) and dtype float64")
    if not bool(torch.isfinite(values).all()):
        raise ValueError("Non-finite pure M5 scientific parameters")
    dynamic = encode_pure_dynamic_block_length_constrained_parameters(
        torch.cat((values[:2], values[4:])), lapse_max=lapse_max, epsilon=epsilon)
    return torch.cat((dynamic[:2], values[2:4], dynamic[2:]))


@dataclass(frozen=True)
class Checkpoint:
    """One complete parameter combination, compatible with M5 journal structure."""

    raw: tuple[float, ...]
    weights: tuple[float, float]
    mode: str = "joint"

    def __post_init__(self):
        if self.mode != "joint":
            raise ValueError("Pure M5 supports only the joint-prior readout")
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
