"""Frozen initialization records for Pure_dynamic_block_length's five pooled
fitted parameters."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import torch

from .parameters import encode_pure_dynamic_block_length_constrained_parameters


@dataclass(frozen=True)
class PureDynamicBlockLengthInitializationSpec:
    """One start in ``(ell_short,ell_long,ah,delta0,bh)`` order.

    ``source_m2_dynamic_block_length_start_id`` names the
    M2_dynamic_block_length_v1 start (1-8) whose five shared coordinates this
    row must preserve exactly (the sensory ``w,s0,kappa`` are dropped, exactly
    as Pure_action_v1 drops them from M0's starts).
    """

    start_id: int
    source_m2_dynamic_block_length_start_id: int
    ell_short: float
    ell_long: float
    ah: float
    delta0: float
    bh: float
    purpose: str

    @property
    def hazard_at_center(self) -> float:
        return float(torch.sigmoid(torch.tensor(self.ah, dtype=torch.float64)))

    @property
    def theta_short(self) -> float:
        return float(torch.sigmoid(torch.tensor(-self.delta0, dtype=torch.float64)))

    @property
    def theta_long(self) -> float:
        return float(torch.sigmoid(torch.tensor(self.delta0, dtype=torch.float64)))

    def as_dict(self) -> dict[str, int | float | str]:
        return asdict(self)

    def constrained_tensor(
        self,
        *,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        return torch.tensor(
            [self.ell_short, self.ell_long, self.ah, self.delta0, self.bh],
            dtype=dtype,
            device=device,
        )

    def raw_tensor(
        self,
        *,
        lapse_max: float = 1.0,
        epsilon: float = 1e-10,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        return encode_pure_dynamic_block_length_constrained_parameters(
            self.constrained_tensor(dtype=dtype, device=device),
            lapse_max=lapse_max,
            epsilon=epsilon,
        )


def validate_pure_dynamic_block_length_initialization_table(
    initializations: Iterable[PureDynamicBlockLengthInitializationSpec],
    *,
    lapse_max: float = 1.0,
    expected_count: int = 8,
) -> tuple[PureDynamicBlockLengthInitializationSpec, ...]:
    """Validate IDs, uniqueness, bounds, variation, and finite raw transforms."""

    records = tuple(sorted(initializations, key=lambda item: item.start_id))
    if len(records) != expected_count:
        raise ValueError(f"Expected exactly {expected_count} Pure_dynamic_block_length starts")
    if [item.start_id for item in records] != list(range(1, expected_count + 1)):
        raise ValueError("Pure_dynamic_block_length start IDs must be consecutive from one")
    if sorted(item.source_m2_dynamic_block_length_start_id for item in records) != list(range(1, expected_count + 1)):
        raise ValueError(
            "Pure_dynamic_block_length starts must preserve M2_dynamic_block_length's eight source IDs exactly once"
        )
    vectors = [(x.ell_short, x.ell_long, x.ah, x.delta0, x.bh) for x in records]
    if len(set(vectors)) != len(vectors):
        raise ValueError("Pure_dynamic_block_length initialization vectors must be unique")
    for item in records:
        if not item.purpose.strip():
            raise ValueError("Every Pure_dynamic_block_length initialization needs a purpose")
        if item.delta0 <= 0.0:
            raise ValueError("Pure_dynamic_block_length starts require positive delta0")
        if not 0.0 < item.ell_short < lapse_max or not 0.0 < item.ell_long < lapse_max:
            raise ValueError("Pure_dynamic_block_length lapse starts lie outside open bounds")
        if item.bh < 0.0:
            raise ValueError("Pure_dynamic_block_length bh starts must be nonnegative")
        if not bool(torch.all(torch.isfinite(item.raw_tensor(lapse_max=lapse_max)))):
            raise ValueError("Every Pure_dynamic_block_length start must map to finite raw coordinates")
    if len({item.bh for item in records}) < 2:
        raise ValueError("Pure_dynamic_block_length initialization bh values must vary")
    return records
