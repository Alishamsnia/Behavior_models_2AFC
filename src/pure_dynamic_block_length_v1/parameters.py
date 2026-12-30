"""Pooled parameter transformations for Pure_dynamic_block_length_v1.

Pure_dynamic_block_length_v1 is M2_dynamic_block_length_v1 with its sensory
readout removed, exactly as Pure_action_v1 relates to its sensory parent: it
does not decode ``w``/``s0``/``kappa`` and has no duration-dependent sensory
evidence of any kind. It keeps the two category-dependent lapse rates, the
hazard anchor ``ah``, M2's static prototype contrast ``delta0`` (the learned
ratio), and the nonnegative run-length hazard slope ``bh``.

Every transform reproduces its parent's own transform exactly: the lapse
rates use M0's ``lapse_max*sigmoid(raw)``, ``ah`` is unconstrained as in M2,
``delta0`` and ``bh`` use ``softplus(raw)+epsilon`` as in
M2_dynamic_block_length_v1. The hazard formula delegates to the shared,
independently-authored ``capped_tail_hazard``
(``m0_sensory_v1.model.capped_tail_hsmm``) -- the single production
definition of that formula. There is no prototype-learning rate and no delta
update: ``delta0`` is static for the whole session.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

from m0_sensory_v1.model.capped_tail_hsmm import capped_tail_hazard


PURE_DYNAMIC_BLOCK_LENGTH_PARAMETER_ORDER = ("ell_short", "ell_long", "ah", "delta0", "bh")


@dataclass(frozen=True)
class PureDynamicBlockLengthParameters:
    """Two lapse rates, the hazard anchor, static prototype contrast, and hazard slope."""

    ell_short: torch.Tensor
    ell_long: torch.Tensor
    ah: torch.Tensor
    delta0: torch.Tensor
    bh: torch.Tensor

    def prototypes(self, delta: torch.Tensor | None = None) -> torch.Tensor:
        """Return static ``(0.5,sigmoid(-delta0),sigmoid(delta0))`` in ``(N,S,L)`` order.

        Exactly M2's own formula, identical to
        ``M2DynamicBlockLengthParameters.prototypes``.
        """

        active = self.delta0 if delta is None else delta
        neutral = torch.ones_like(active) * 0.5
        long = torch.sigmoid(active)
        short = torch.sigmoid(-active)
        return torch.stack((neutral, short, long), dim=-1)

    def hazard(self, run_length: torch.Tensor, *, center: int = 23) -> torch.Tensor:
        """Return ``sigmoid(ah+bh*(r-center))`` via the shared kernel formula."""

        return capped_tail_hazard(self.ah, self.bh, run_length, center=center)

    def as_tensor(self) -> torch.Tensor:
        """Stack values as ``(ell_short,ell_long,ah,delta0,bh)``."""

        return torch.stack(
            (self.ell_short, self.ell_long, self.ah, self.delta0, self.bh), dim=-1,
        )

    def with_explicit_bh(self, value: float | torch.Tensor) -> "PureDynamicBlockLengthParameters":
        """Return a copy with ``bh`` pinned to an explicit nonnegative scalar."""

        slope = torch.as_tensor(value, dtype=self.ah.dtype, device=self.ah.device)
        if slope.ndim != 0 or not bool(torch.isfinite(slope) & (slope >= 0)):
            raise ValueError("Explicit bh must be a finite nonnegative scalar")
        return replace(self, bh=slope)


def _inverse_softplus(value: torch.Tensor) -> torch.Tensor:
    return value + torch.log(-torch.expm1(-value))


def decode_pure_dynamic_block_length_raw_parameters(
    raw_parameters: torch.Tensor,
    *,
    lapse_max: float = 1.0,
    epsilon: float = 1e-10,
) -> PureDynamicBlockLengthParameters:
    r"""Decode Pure_dynamic_block_length's five unconstrained coordinates.

    Purpose
    -------
    Convert raw optimizer coordinates into the two lapse rates, the hazard
    anchor, the static prototype contrast, and the hazard slope, reproducing
    each parent transform exactly without carrying any sensory coordinate.

    Mathematical definition
    -----------------------
    .. math::

       \ell_k=\ell_{\max}\operatorname{sigmoid}(\widetilde\ell_k),\quad
       a_h=\widetilde a_h,\quad
       \delta_0=\operatorname{softplus}(\widetilde\delta_0)+\epsilon,\quad
       b_h=\operatorname{softplus}(\widetilde b_h)+\epsilon.

    Input units and shapes
    ----------------------
    A floating tensor with final dimension five, in
    ``(ell_short,ell_long,ah,delta0,bh)`` order.

    Returned quantities and shapes
    ------------------------------
    Returns named tensors preserving leading shape, dtype, device, and graph.

    Constraints
    -----------
    Finite raw values imply ``0<ell<lapse_max``, ``delta0>0``, and ``bh>0``.

    Numerical stability
    -------------------
    Torch's stable sigmoid and softplus are used with the registered epsilon.

    Causal restrictions
    -------------------
    Decoding receives no trial, outcome, or session data.

    Important edge cases
    --------------------
    Exact ``bh=0`` is intentionally unavailable through the free decoder and
    must be constructed directly via ``with_explicit_bh(0.0)``.

    Related tests
    -------------
    ``test_pure_dynamic_block_length_parameter_round_trip``.
    """

    if not isinstance(raw_parameters, torch.Tensor):
        raise TypeError("raw_parameters must be a torch.Tensor")
    if not raw_parameters.is_floating_point():
        raise TypeError("raw_parameters must use a floating dtype")
    if raw_parameters.ndim == 0 or raw_parameters.shape[-1] != 5:
        raise ValueError("Pure_dynamic_block_length raw_parameters must have final dimension 5")
    if not 0.0 < lapse_max <= 1.0 or epsilon <= 0.0:
        raise ValueError("lapse_max must lie in (0, 1] and epsilon must be positive")
    raw_ell_short, raw_ell_long, raw_ah, raw_delta0, raw_bh = raw_parameters.unbind(dim=-1)
    return PureDynamicBlockLengthParameters(
        ell_short=lapse_max * torch.sigmoid(raw_ell_short),
        ell_long=lapse_max * torch.sigmoid(raw_ell_long),
        ah=raw_ah,
        delta0=F.softplus(raw_delta0) + epsilon,
        bh=F.softplus(raw_bh) + epsilon,
    )


def encode_pure_dynamic_block_length_constrained_parameters(
    constrained_parameters: torch.Tensor,
    *,
    lapse_max: float = 1.0,
    epsilon: float = 1e-10,
) -> torch.Tensor:
    r"""Encode readable Pure_dynamic_block_length values to raw coordinates.

    Purpose
    -------
    Initialize this model from scientific values, mirroring each parent
    inverse transform exactly.

    Mathematical definition
    -----------------------
    .. math::

       \widetilde\ell_k=\operatorname{logit}(\ell_k/\ell_{\max}),\quad
       \widetilde\delta_0=\operatorname{softplus}^{-1}(\delta_0-\epsilon),\quad
       \widetilde b_h=\operatorname{softplus}^{-1}(b_h-\epsilon).

    Input units and shapes
    ----------------------
    A floating tensor with final dimension five.

    Returned quantities and shapes
    ------------------------------
    Returns a raw tensor of identical shape, dtype, and device.

    Constraints
    -----------
    Requires open lapse bounds, finite ``ah``, ``delta0>epsilon``, and
    ``bh>epsilon``.

    Numerical stability
    -------------------
    Inverse softplus uses ``x + log(-expm1(-x))`` to avoid overflow/cancellation.

    Important edge cases
    --------------------
    The exact ``bh=0`` boundary is rejected because its raw value is infinite;
    use ``with_explicit_bh(0.0)`` for boundary tests instead.

    Related tests
    -------------
    ``test_pure_dynamic_block_length_parameter_round_trip``.
    """

    if not isinstance(constrained_parameters, torch.Tensor):
        raise TypeError("constrained_parameters must be a torch.Tensor")
    if not constrained_parameters.is_floating_point():
        raise TypeError("constrained_parameters must use a floating dtype")
    if constrained_parameters.ndim == 0 or constrained_parameters.shape[-1] != 5:
        raise ValueError(
            "Pure_dynamic_block_length constrained_parameters must have final dimension 5"
        )
    if not 0.0 < lapse_max <= 1.0 or epsilon <= 0.0:
        raise ValueError("lapse_max must lie in (0, 1] and epsilon must be positive")
    ell_short, ell_long, ah, delta0, bh = constrained_parameters.unbind(dim=-1)
    valid_lapse = (
        (ell_short > 0.0) & (ell_short < lapse_max)
        & (ell_long > 0.0) & (ell_long < lapse_max)
    )
    if not bool(torch.all(valid_lapse).detach().cpu()):
        raise ValueError("Pure_dynamic_block_length constrained lapse rates lie outside their open bounds")
    if not bool(torch.all(torch.isfinite(ah)).detach().cpu()):
        raise ValueError("Pure_dynamic_block_length hazard logits must be finite")
    if not bool(torch.all(torch.isfinite(delta0) & (delta0 > epsilon)).detach().cpu()):
        raise ValueError("Pure_dynamic_block_length delta0 must be finite and greater than epsilon")
    if not bool(torch.all(torch.isfinite(bh) & (bh > epsilon)).detach().cpu()):
        raise ValueError("Pure_dynamic_block_length bh must be finite and greater than epsilon")
    return torch.stack(
        (
            torch.logit(ell_short / lapse_max),
            torch.logit(ell_long / lapse_max),
            ah,
            _inverse_softplus(delta0 - epsilon),
            _inverse_softplus(bh - epsilon),
        ),
        dim=-1,
    )
