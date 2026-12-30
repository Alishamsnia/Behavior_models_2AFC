"""Settings and training objective of the lapse-removed M5 variants.

Histories and readout are the unchanged full-M5 functions. The readout still
calls M0's ``lapse_mixture``; with a removed lapse equal to exactly zero,
``(1 - 0) * q + 0.5 * 0`` is exactly ``q`` for that category.
"""

from dataclasses import asdict, dataclass, fields

from m5_joint_history_v1.model import ModelSettings as FullModelSettings
from m5_joint_history_v1.model import Objective as FullObjective

from .parameters import decode, validate_lapse_mode


@dataclass(frozen=True)
class ModelSettings(FullModelSettings):
    """Full-M5 numerical settings plus the removed-lapse selection."""

    lapse_mode: str = "none"

    def __post_init__(self):
        super().__post_init__()
        validate_lapse_mode(self.lapse_mode)
        if self.kappa_mode != "free":
            raise ValueError("Lapse-removed M5 variants use a free kappa")

    def full_settings(self):
        """The parent full-M5 settings (same numerics, lapses intact)."""
        names = {f.name for f in fields(FullModelSettings)}
        return FullModelSettings(**{k: v for k, v in asdict(self).items() if k in names})


class Objective(FullObjective):
    """Pooled full-M5 training objective with the removed lapse(s) fixed at zero."""

    def __init__(self, sessions, moments, settings, *, required_role="train"):
        if not isinstance(settings, ModelSettings):
            raise TypeError("A lapse-removed objective requires lapse-removed ModelSettings")
        super().__init__(sessions, moments, settings, required_role=required_role)

    def parameters(self, raw):
        return decode(raw, self.settings.lapse_mode, lapse_max=self.settings.lapse_max,
                      epsilon=self.settings.parameter_epsilon)
