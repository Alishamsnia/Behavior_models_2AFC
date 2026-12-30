"""Seven raw coordinates and one direct closed-interval mixture weight."""

from dataclasses import dataclass
import torch
from m0_sensory_v1.model.parameters import (
    DecodedParameters, decode_raw_parameters, encode_constrained_parameters,
)

PARAMETER_ORDER = (
    "w", "s0", "ell_short", "ell_long", "kappa", "action_logit",
    "wsls_logit", "weight_action",
)
BLOCK_INDICES = {"sensory": (0, 1, 2, 3, 4), "action": (5,), "wsls": (6,)}


@dataclass(frozen=True)
class Parameters:
    common: DecodedParameters
    action_logit: torch.Tensor
    wsls_logit: torch.Tensor

    @property
    def alpha_action(self):
        return torch.sigmoid(self.action_logit)

    @property
    def alpha_wsls(self):
        return torch.sigmoid(self.wsls_logit)

    def as_tensor(self):
        return torch.cat((self.common.as_tensor(), torch.stack((
            self.action_logit, self.wsls_logit))))


def decode(raw, *, lapse_max=1.0, epsilon=1e-10):
    """Use unchanged M0 sensory transforms and M1 learning-logit conventions."""
    if raw.shape != (7,) or raw.dtype != torch.float64:
        raise ValueError("M5 pair raw parameters must have shape (7,) and dtype float64")
    if not bool(torch.isfinite(raw).all()):
        raise FloatingPointError("Non-finite M5 pair raw parameters")
    p = Parameters(decode_raw_parameters(raw[:5], lapse_max=lapse_max, epsilon=epsilon),
                   raw[5], raw[6])
    if not bool(torch.isfinite(p.as_tensor()).all()) or not bool(p.common.kappa > 0):
        raise FloatingPointError("Invalid decoded M5 pair parameters")
    return p


def encode(values, *, lapse_max=1.0, epsilon=1e-10):
    """Encode seven scientific coordinates; learning rates are stored as logits."""
    if values.shape != (7,) or values.dtype != torch.float64:
        raise ValueError("M5 pair scientific parameters must have shape (7,) and dtype float64")
    if not bool(torch.isfinite(values).all()):
        raise ValueError("Non-finite scientific parameters")
    return torch.cat((encode_constrained_parameters(
        values[:5], lapse_max=lapse_max, epsilon=epsilon), values[5:]))


def validate_weights(weights):
    """One independent direct weight; WSLS has exactly its complement."""
    if weights.shape != (1,) or weights.dtype != torch.float64:
        raise ValueError("M5 pair weights must be one float64 direct coordinate")
    if not bool(torch.isfinite(weights).all()):
        raise ValueError("Non-finite M5 pair weight")
    if not bool(((weights >= 0) & (weights <= 1)).all()):
        raise ValueError("M5 pair action weight must lie in [0, 1]")


@dataclass(frozen=True)
class Checkpoint:
    """Complete vector; explicit sensory_only fallback follows the full M5 policy.

    Sensory-only is the neutral-history limit, represented separately rather
    than pretending finite sigmoid learning logits give exactly zero alpha.
    """
    raw: tuple[float, ...]
    weights: tuple[float]
    mode: str = "joint"

    def __post_init__(self):
        if self.mode not in {"joint", "sensory_only"}:
            raise ValueError("Unknown M5 pair checkpoint mode")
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
