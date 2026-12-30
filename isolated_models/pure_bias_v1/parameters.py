"""Three fitted coordinates: two lapse rates and the internal bias kappa.

Pure_bias_v1 has no sensory readout and no history state. It keeps exactly
two pieces of M0: the decision-cost bias ``kappa`` (same raw coordinate,
``kappa = exp(raw_log_kappa)``, exactly as
``m0_sensory_v1.model.parameters.decode_raw_parameters``) and the
category-dependent lapse (``ell = lapse_max * sigmoid(raw)``). The order
follows the prior-only family convention: lapses first, then the model's own
coordinate.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


PURE_BIAS_PARAMETER_ORDER = ("ell_short", "ell_long", "kappa")


@dataclass(frozen=True)
class PureBiasDecodedParameters:
    """The two lapse rates, kappa, and the derived non-lapse P(long)."""

    ell_short: torch.Tensor
    ell_long: torch.Tensor
    kappa: torch.Tensor
    log_kappa: torch.Tensor
    bias_probability_long: torch.Tensor

    def as_tensor(self) -> torch.Tensor:
        """Stack fitted parameters as ``(ell_short, ell_long, kappa)``."""

        return torch.stack((self.ell_short, self.ell_long, self.kappa), dim=-1)


def _validate(values, lapse_max, epsilon):
    if not isinstance(values, torch.Tensor) or not values.is_floating_point():
        raise TypeError("Parameters must be a floating torch tensor")
    if values.ndim == 0 or values.shape[-1] != 3:
        raise ValueError("Pure_bias parameters must have final dimension 3")
    if not 0 < lapse_max <= 1 or epsilon <= 0:
        raise ValueError("Invalid lapse bound or epsilon")
    if not bool(torch.isfinite(values).all()):
        raise ValueError("All parameter coordinates must be finite")


def decode_pure_bias_raw_parameters(
    raw_parameters: torch.Tensor,
    *,
    lapse_max: float = 1.0,
    epsilon: float = 1e-10,
) -> PureBiasDecodedParameters:
    r"""Decode the unconstrained three-parameter vector.

    .. math::

       \ell_k=\ell_{\max}\operatorname{sigmoid}(\widetilde\ell_k),\qquad
       \kappa=\exp(\widetilde{\log\kappa}),\qquad
       q=\operatorname{sigmoid}(\operatorname{logit}(0.5)-\log\kappa)=\frac{1}{1+\kappa}.

    ``epsilon`` is accepted for call-site parity with every sibling decoder
    and is unused: M0 itself applies no additive floor to ``kappa`` or to a
    lapse rate.
    """

    _validate(raw_parameters, lapse_max, epsilon)
    short, long, log_kappa = raw_parameters.unbind(dim=-1)
    return PureBiasDecodedParameters(
        ell_short=lapse_max * torch.sigmoid(short),
        ell_long=lapse_max * torch.sigmoid(long),
        kappa=torch.exp(log_kappa),
        log_kappa=log_kappa,
        bias_probability_long=torch.sigmoid(-log_kappa),
    )


def encode_pure_bias_constrained_parameters(
    constrained_parameters: torch.Tensor,
    *,
    lapse_max: float = 1.0,
    epsilon: float = 1e-10,
) -> torch.Tensor:
    """Invert :func:`decode_pure_bias_raw_parameters`."""

    _validate(constrained_parameters, lapse_max, epsilon)
    short, long, kappa = constrained_parameters.unbind(dim=-1)
    if not bool(((short > 0) & (short < lapse_max) & (long > 0) & (long < lapse_max)).all()):
        raise ValueError("Lapse rates must lie inside their open bounds")
    if not bool((kappa > 0).all()):
        raise ValueError("kappa must be positive")
    return torch.stack(
        (torch.logit(short / lapse_max), torch.logit(long / lapse_max), torch.log(kappa)),
        dim=-1,
    )
