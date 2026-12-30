"""Exactly eight frozen starts: M0's own (ell_short, ell_long, kappa) rows by ID."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import torch

from .parameters import encode_pure_bias_constrained_parameters


@dataclass(frozen=True)
class PureBiasInitializationSpec:
    """One Pure_bias start in ``(ell_short, ell_long, kappa)`` order."""

    start_id: int
    ell_short: float
    ell_long: float
    kappa: float
    purpose: str

    def as_dict(self) -> dict[str, int | float | str]:
        return asdict(self)

    def constrained_tensor(
        self,
        *,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        return torch.tensor([self.ell_short, self.ell_long, self.kappa], dtype=dtype, device=device)

    def raw_tensor(
        self,
        *,
        lapse_max: float = 1.0,
        epsilon: float = 1e-10,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        return encode_pure_bias_constrained_parameters(
            self.constrained_tensor(dtype=dtype, device=device),
            lapse_max=lapse_max,
            epsilon=epsilon,
        )


def validate_pure_bias_initialization_table(
    initializations: Iterable[PureBiasInitializationSpec],
    *,
    lapse_max: float = 1.0,
    expected_count: int = 8,
) -> tuple[PureBiasInitializationSpec, ...]:
    """Validate IDs, uniqueness, bounds, variation, and finite raw transforms."""

    records = tuple(sorted(initializations, key=lambda item: item.start_id))
    if len(records) != expected_count:
        raise ValueError(f"Expected exactly {expected_count} Pure_bias starts")
    if [item.start_id for item in records] != list(range(1, expected_count + 1)):
        raise ValueError("Pure_bias start IDs must be consecutive from one")
    vectors = [(x.ell_short, x.ell_long, x.kappa) for x in records]
    if len(set(vectors)) != len(vectors):
        raise ValueError("Pure_bias initialization vectors must be unique")
    for item in records:
        if not item.purpose.strip():
            raise ValueError("Every Pure_bias initialization needs a purpose")
        if not 0.0 < item.ell_short < lapse_max or not 0.0 < item.ell_long < lapse_max:
            raise ValueError("Pure_bias lapse starts lie outside open bounds")
        if not item.kappa > 0.0:
            raise ValueError("Pure_bias kappa starts must be positive")
        raw = item.raw_tensor(lapse_max=lapse_max)
        if not bool(torch.all(torch.isfinite(raw))):
            raise ValueError("Every Pure_bias start must map to finite raw coordinates")
    if len({item.kappa for item in records}) < 2:
        raise ValueError("Pure_bias kappa starts must vary")
    if len({(item.ell_short, item.ell_long) for item in records}) < 2:
        raise ValueError("Pure_bias lapse configurations must vary across starts")
    return records
