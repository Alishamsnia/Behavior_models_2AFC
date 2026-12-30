"""Pooled parameter transformations for Pure_static_block_length_v1.

Pure_static_block_length_v1 is M2_hmm_static_v1 with its sensory readout
removed, exactly as Pure_action_v1 relates to its sensory parent: it does
not decode ``w``/``s0``/``kappa`` and has no duration-dependent sensory
evidence of any kind. It keeps the two category-dependent lapse rates, the
constant biased-hazard logit ``ah``, and M2's static prototype contrast
``delta0`` (the learned ratio).

Every transform reproduces M2_hmm_static_v1's own transform exactly
(``m0_sensory_v1.model.m2_parameters``): the lapse rates use M0's
``lapse_max*sigmoid(raw)``, ``ah`` is unconstrained with
``h_B=sigmoid(ah)``, and ``delta0`` uses ``softplus(raw)+epsilon``. There is
no prototype-learning rate and no run-length dependence: the hazard is a
single constant and ``delta0`` is static for the whole session.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


PURE_STATIC_BLOCK_LENGTH_PARAMETER_ORDER = ("ell_short", "ell_long", "ah", "delta0")


@dataclass(frozen=True)
class PureStaticBlockLengthParameters:
    """Two lapse rates, the constant hazard logit, and the static prototype contrast."""

    ell_short: torch.Tensor
    ell_long: torch.Tensor
    ah: torch.Tensor
    delta0: torch.Tensor

    @property
    def hazard(self) -> torch.Tensor:
        """Return the constant biased hazard ``h_B=sigmoid(ah)`` (M2's own formula)."""

        return torch.sigmoid(self.ah)

    def prototypes(self) -> torch.Tensor:
        """Return static ``(0.5,sigmoid(-delta0),sigmoid(delta0))`` in ``(N,S,L)`` order.

        Exactly M2's own formula, identical to ``M2DecodedParameters.prototypes``.
        """

        neutral = torch.ones_like(self.delta0) * 0.5
        long = torch.sigmoid(self.delta0)
        short = torch.sigmoid(-self.delta0)
        return torch.stack((neutral, short, long), dim=-1)

    def as_tensor(self) -> torch.Tensor:
        """Stack values as ``(ell_short,ell_long,ah,delta0)``."""

        return torch.stack((self.ell_short, self.ell_long, self.ah, self.delta0), dim=-1)


def _inverse_softplus(value: torch.Tensor) -> torch.Tensor:
    return value + torch.log(-torch.expm1(-value))


def decode_pure_static_block_length_raw_parameters(
    raw_parameters: torch.Tensor,
    *,
    lapse_max: float = 1.0,
    epsilon: float = 1e-10,
) -> PureStaticBlockLengthParameters:
    r"""Decode Pure_static_block_length's four unconstrained coordinates.

    Purpose
    -------
    Convert raw optimizer coordinates into the two lapse rates, the constant
    hazard logit, and the static prototype contrast, reproducing M2's own
    transforms exactly without carrying any sensory coordinate.

    Mathematical definition
    -----------------------
    .. math::

       \ell_k=\ell_{\max}\operatorname{sigmoid}(\widetilde\ell_k),\quad
       a_h=\widetilde a_h,\quad h_B=\operatorname{sigmoid}(a_h),\quad
       \delta_0=\operatorname{softplus}(\widetilde\delta_0)+\epsilon.

    Input units and shapes
    ----------------------
    A floating tensor with final dimension four, in
    ``(ell_short,ell_long,ah,delta0)`` order.

    Returned quantities and shapes
    ------------------------------
    Returns named tensors preserving leading shape, dtype, device, and graph.

    Constraints
    -----------
    Finite raw values imply ``0<ell<lapse_max``, ``0<h_B<1``, and ``delta0>0``.

    Numerical stability
    -------------------
    Torch's stable sigmoid and softplus are used with the registered epsilon.

    Causal restrictions
    -------------------
    Decoding receives no trial, outcome, or session data.

    Important edge cases
    --------------------
    The exact ``delta0=0`` boundary is unavailable through the free decoder.

    Related tests
    -------------
    ``test_parameter_round_trip``.
    """

    if not isinstance(raw_parameters, torch.Tensor):
        raise TypeError("raw_parameters must be a torch.Tensor")
    if not raw_parameters.is_floating_point():
        raise TypeError("raw_parameters must use a floating dtype")
    if raw_parameters.ndim == 0 or raw_parameters.shape[-1] != 4:
        raise ValueError("Pure_static_block_length raw_parameters must have final dimension 4")
    if not 0.0 < lapse_max <= 1.0 or epsilon <= 0.0:
        raise ValueError("lapse_max must lie in (0, 1] and epsilon must be positive")
    raw_ell_short, raw_ell_long, raw_ah, raw_delta0 = raw_parameters.unbind(dim=-1)
    return PureStaticBlockLengthParameters(
        ell_short=lapse_max * torch.sigmoid(raw_ell_short),
        ell_long=lapse_max * torch.sigmoid(raw_ell_long),
        ah=raw_ah,
        delta0=F.softplus(raw_delta0) + epsilon,
    )


def encode_pure_static_block_length_constrained_parameters(
    constrained_parameters: torch.Tensor,
    *,
    lapse_max: float = 1.0,
    epsilon: float = 1e-10,
) -> torch.Tensor:
    r"""Encode readable Pure_static_block_length values to raw coordinates.

    Purpose
    -------
    Initialize this model from scientific values, mirroring M2's own inverse
    transforms exactly.

    Mathematical definition
    -----------------------
    .. math::

       \widetilde\ell_k=\operatorname{logit}(\ell_k/\ell_{\max}),\quad
       \widetilde a_h=a_h,\quad
       \widetilde\delta_0=\operatorname{softplus}^{-1}(\delta_0-\epsilon).

    Input units and shapes
    ----------------------
    A floating tensor with final dimension four.

    Returned quantities and shapes
    ------------------------------
    Returns a raw tensor of identical shape, dtype, and device.

    Constraints
    -----------
    Requires open lapse bounds, finite ``ah``, and ``delta0>epsilon``.

    Numerical stability
    -------------------
    Inverse softplus uses ``x + log(-expm1(-x))`` to avoid overflow/cancellation,
    the same expression as ``encode_m2_constrained_parameters``.

    Important edge cases
    --------------------
    The exact ``delta0=0`` boundary is rejected because its raw value is infinite.

    Related tests
    -------------
    ``test_parameter_round_trip``.
    """

    if not isinstance(constrained_parameters, torch.Tensor):
        raise TypeError("constrained_parameters must be a torch.Tensor")
    if not constrained_parameters.is_floating_point():
        raise TypeError("constrained_parameters must use a floating dtype")
    if constrained_parameters.ndim == 0 or constrained_parameters.shape[-1] != 4:
        raise ValueError("Pure_static_block_length constrained_parameters must have final dimension 4")
    if not 0.0 < lapse_max <= 1.0 or epsilon <= 0.0:
        raise ValueError("lapse_max must lie in (0, 1] and epsilon must be positive")
    ell_short, ell_long, ah, delta0 = constrained_parameters.unbind(dim=-1)
    valid_lapse = (
        (ell_short > 0.0) & (ell_short < lapse_max)
        & (ell_long > 0.0) & (ell_long < lapse_max)
    )
    if not bool(torch.all(valid_lapse).detach().cpu()):
        raise ValueError("Pure_static_block_length constrained lapse rates lie outside their open bounds")
    if not bool(torch.all(torch.isfinite(ah)).detach().cpu()):
        raise ValueError("Pure_static_block_length hazard logits must be finite")
    if not bool(torch.all(torch.isfinite(delta0) & (delta0 > epsilon)).detach().cpu()):
        raise ValueError("Pure_static_block_length delta0 must be finite and greater than epsilon")
    return torch.stack(
        (
            torch.logit(ell_short / lapse_max),
            torch.logit(ell_long / lapse_max),
            ah,
            _inverse_softplus(delta0 - epsilon),
        ),
        dim=-1,
    )
