"""Exactly eight frozen joint starts, preserving M0 lapse pairs by start ID."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import torch

from .parameters import encode_extended_wsls_two_rates_constrained_parameters


@dataclass(frozen=True)
class ExtendedWslsTwoRatesInitializationSpec:
    """One Extended_WSLS_two_rates start in ``(ell_short, ell_long, a_win, a_loss)`` order."""

    start_id: int
    ell_short: float
    ell_long: float
    a_win: float
    a_loss: float
    purpose: str

    @property
    def alpha_win(self):
        return float(torch.sigmoid(torch.tensor(self.a_win, dtype=torch.float64)))

    @property
    def alpha_loss(self):
        return float(torch.sigmoid(torch.tensor(self.a_loss, dtype=torch.float64)))

    def as_dict(self) -> dict[str, int | float | str]:
        """Return JSON-safe constrained initialization values."""

        return asdict(self)

    def constrained_tensor(
        self,
        *,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Return ``(ell_short, ell_long, a_win, a_loss)`` coordinates."""

        return torch.tensor(
            [self.ell_short, self.ell_long, self.a_win, self.a_loss], dtype=dtype, device=device
        )

    def raw_tensor(
        self,
        *,
        lapse_max: float = 1.0,
        epsilon: float = 1e-10,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Return the four unconstrained optimizer coordinates."""

        return encode_extended_wsls_two_rates_constrained_parameters(
            self.constrained_tensor(dtype=dtype, device=device),
            lapse_max=lapse_max,
            epsilon=epsilon,
        )


def validate_extended_wsls_two_rates_initialization_table(
    initializations: Iterable[ExtendedWslsTwoRatesInitializationSpec],
    *,
    lapse_max: float = 1.0,
    expected_count: int = 8,
) -> tuple[ExtendedWslsTwoRatesInitializationSpec, ...]:
    """Validate IDs, uniqueness, bounds, variation, and finite raw transforms."""

    records = tuple(sorted(initializations, key=lambda item: item.start_id))
    if len(records) != expected_count:
        raise ValueError(f"Expected exactly {expected_count} Extended_WSLS_two_rates starts")
    if [item.start_id for item in records] != list(range(1, expected_count + 1)):
        raise ValueError("Extended_WSLS_two_rates start IDs must be consecutive from one")
    vectors = [(x.ell_short, x.ell_long, x.a_win, x.a_loss) for x in records]
    if len(set(vectors)) != len(vectors):
        raise ValueError("Extended_WSLS_two_rates initialization vectors must be unique")
    for item in records:
        if not item.purpose.strip():
            raise ValueError("Every Extended_WSLS_two_rates initialization needs a purpose")
        if not 0.0 < item.ell_short < lapse_max or not 0.0 < item.ell_long < lapse_max:
            raise ValueError("Extended_WSLS_two_rates lapse starts lie outside open bounds")
        if not torch.isfinite(torch.tensor([item.a_win, item.a_loss], dtype=torch.float64)).all():
            raise ValueError("Extended_WSLS_two_rates learning-rate logits must be finite")
        raw = item.raw_tensor(lapse_max=lapse_max)
        if not bool(torch.all(torch.isfinite(raw))):
            raise ValueError("Every Extended_WSLS_two_rates start must map to finite raw coordinates")
    if any(len({getattr(item, name) for item in records}) < 2 for name in ("a_win", "a_loss")):
        raise ValueError("Extended_WSLS_two_rates initialization learning-rate logits must vary")
    if len({(item.ell_short, item.ell_long) for item in records}) < 2:
        raise ValueError("Extended_WSLS_two_rates lapse configurations must vary across starts")
    return records
