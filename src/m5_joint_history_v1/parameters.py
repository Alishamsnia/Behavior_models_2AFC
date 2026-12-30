"""M5 internal coordinates and exact closed-simplex mixture boundaries."""

from dataclasses import dataclass, replace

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
    "wsls_logit", "ah", "delta0", "bh", "weight_action", "weight_wsls",
)
BLOCK_INDICES = {"sensory": (0, 1, 2, 3, 4), "action": (5,),
                 "wsls": (6,), "dynamic": (7, 8, 9)}


def validate_kappa_mode(mode):
    """Only a free bias or the exact neutral decision-cost ratio is supported."""
    if not isinstance(mode, str) or mode not in {"free", "fixed_one"}:
        raise ValueError("kappa_mode must be free or fixed_one")


def free_raw_indices(kappa_mode="free"):
    validate_kappa_mode(kappa_mode)
    return tuple(i for i in range(10) if kappa_mode == "free" or i != 4)


def free_parameter_order(kappa_mode="free"):
    validate_kappa_mode(kappa_mode)
    return tuple(p for p in PARAMETER_ORDER if kappa_mode == "free" or p != "kappa")


def raw_for_kappa_mode(raw, kappa_mode):
    """Retain the legacy storage layout, but detach the immutable log-kappa slot.

    Non-neutral fixed inputs are rejected, never silently repaired at inference.
    Initialization projection is an explicit Checkpoint operation instead.
    """
    validate_kappa_mode(kappa_mode)
    if kappa_mode == "free":
        return raw
    if raw.shape != (10,) or not bool(raw[4] == 0):
        raise ValueError("fixed_one requires stored log(kappa) to be exactly zero")
    return torch.cat((raw[:4], raw.new_zeros(1), raw[5:]))


def validate_checkpoint_mode(checkpoint, kappa_mode):
    validate_kappa_mode(kappa_mode)
    if checkpoint.kappa_mode != kappa_mode:
        raise ValueError("Checkpoint kappa_mode does not match the model")
    raw_for_kappa_mode(checkpoint.raw_tensor(), kappa_mode)


@dataclass(frozen=True)
class Parameters:
    """Decoded scientific parameters; learning logits follow M1 conventions."""

    common: DecodedParameters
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
        return torch.cat((self.common.as_tensor(), torch.stack((
            self.action_logit, self.wsls_logit, self.ah, self.delta0, self.bh))))


def decode(raw: torch.Tensor, *, lapse_max=1.0, epsilon=1e-10) -> Parameters:
    r"""Decode ten float64 coordinates using unchanged M0/M2 transforms.

    .. math:: \alpha_A=\sigma(u_A),\quad\alpha_W=\sigma(u_W).

    Inputs contain no observations. Sensory scales, prototype contrast and
    hazard slope use the existing positive transforms; alpha logits remain
    unconstrained. Exact absent-component boundaries belong to the weights.
    """
    if raw.shape != (10,) or raw.dtype != torch.float64:
        raise ValueError("M5 raw parameters must have shape (10,) and dtype float64")
    if not bool(torch.isfinite(raw).all()):
        raise FloatingPointError("Non-finite M5 raw parameters")
    dynamic = decode_m2_dynamic_block_length_raw_parameters(
        torch.cat((raw[:5], raw[7:])), lapse_max=lapse_max, epsilon=epsilon)
    result = Parameters(dynamic.common(), raw[5], raw[6],
                        dynamic.ah, dynamic.delta0, dynamic.bh)
    if not bool(torch.isfinite(result.as_tensor()).all()):
        raise FloatingPointError("Non-finite decoded M5 parameters")
    if not bool(result.common.kappa > 0):
        raise FloatingPointError("M5 kappa underflowed to zero")
    return result


def encode(values: torch.Tensor, *, lapse_max=1.0, epsilon=1e-10):
    """Encode ten scientific coordinates, with alpha stored as logits."""
    if values.shape != (10,) or values.dtype != torch.float64:
        raise ValueError("M5 scientific parameters must have shape (10,) and dtype float64")
    if not bool(torch.isfinite(values).all()):
        raise ValueError("Non-finite scientific parameters")
    dynamic = encode_m2_dynamic_block_length_constrained_parameters(
        torch.cat((values[:5], values[7:])), lapse_max=lapse_max, epsilon=epsilon)
    return torch.cat((dynamic[:5], values[5:7], dynamic[5:]))


def validate_weights(weights):
    """Require a closed probability simplex; never silently clip predictions."""
    if weights.shape != (2,) or weights.dtype != torch.float64:
        raise ValueError("M5 weights must be two float64 direct coordinates")
    if not bool(torch.isfinite(weights).all()):
        raise ValueError("Non-finite M5 weights")
    if not bool((weights >= 0).all() & (weights.sum() <= 1)):
        raise ValueError("M5 weights require a>=0, b>=0, a+b<=1")


@dataclass(frozen=True)
class Checkpoint:
    """An indivisible full parameter combination, including reference mode.

    ``sensory_only`` is an explicit exact-neutral boundary used only when the
    user enables M0 as a protected reference. It is not an extra fitted weight.
    """

    raw: tuple[float, ...]
    weights: tuple[float, float]
    mode: str = "joint"
    kappa_mode: str = "free"

    def __post_init__(self):
        if self.mode not in {"joint", "sensory_only"}:
            raise ValueError("Unknown M5 checkpoint mode")
        decode(self.raw_tensor())
        raw_for_kappa_mode(self.raw_tensor(), self.kappa_mode)
        validate_weights(self.weight_tensor())

    def raw_tensor(self):
        return torch.tensor(self.raw, dtype=torch.float64)

    def weight_tensor(self):
        return torch.tensor(self.weights, dtype=torch.float64)

    def as_dict(self):
        result = {"raw": list(self.raw), "weights": list(self.weights), "mode": self.mode}
        if self.kappa_mode != "free":
            result["kappa_mode"] = self.kappa_mode
        return result

    def with_kappa_mode(self, kappa_mode):
        """Explicitly project a donor, retaining every other stored coordinate."""
        validate_kappa_mode(kappa_mode)
        raw = list(self.raw)
        if kappa_mode == "fixed_one":
            raw[4] = 0.0
        return replace(self, raw=tuple(raw), kappa_mode=kappa_mode)

    @classmethod
    def from_dict(cls, data):
        return cls(tuple(data["raw"]), tuple(data["weights"]), data["mode"],
                   data.get("kappa_mode", "free"))

