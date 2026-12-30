"""Registry for M0 with kappa fixed at exactly 1.

The configuration is a small overlay on a frozen M0 registry. The M0 file is
loaded with M0's own loader, so every M0 check runs: moments, split,
optimizer, scheduler, convergence and winner rules. Only three things change:

* the model ID, so outputs go to their own folder;
* the eight starts, which are M0's starts with kappa replaced by 1;
* ``kappa_mode = "fixed_one"``, which makes the objective hook hold
  log(kappa) at 0 (see ``objective.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from hashlib import sha256
import json
import math
from pathlib import Path

import torch

from m0_sensory_v1.model.initialization import InitializationSpec
from m0_sensory_v1.registry import ModelRegistry, load_model_registry

from .constants import (
    BASE_MODEL_ID,
    FIXED_KAPPA,
    KAPPA_INDEX,
    KAPPA_MODE,
    MODEL_ID,
    PARAMETER_ORDER,
    SCHEMA_VERSION,
)

_OVERLAY_KEYS = {
    "model_id", "schema_version", "description", "kappa_mode", "fixed_kappa",
    "base_registry", "initialization_table",
}
_TABLE_KEYS = {
    "model_id", "table_version", "frozen", "frozen_before_validation_comparisons",
    "generation_policy", "parameter_order", "duration_unit", "lapse_max",
    "derived_from", "starts",
}


@dataclass(frozen=True)
class FixedKappaRegistry(ModelRegistry):
    """M0 registry whose objective holds log(kappa) at exactly 0.

    The class lives in this package on purpose. A spawned worker that
    receives this registry must import the package to unpickle it, and that
    import installs the objective hook. A worker therefore cannot fit this
    model with a free kappa.
    """

    kappa_mode: str = KAPPA_MODE
    fixed_kappa: float = FIXED_KAPPA
    base_registry_path: Path | None = None
    base_registry_sha256: str = ""

    def __post_init__(self) -> None:
        if self.model_id != MODEL_ID or self.kappa_mode != KAPPA_MODE:
            raise ValueError("FixedKappaRegistry must carry the fixed-kappa identity")
        if self.fixed_kappa != FIXED_KAPPA:
            raise ValueError("Only kappa = 1 is supported")
        for start in self.initializations:
            if start.kappa != FIXED_KAPPA:
                raise ValueError(f"Start {start.start_id} does not have kappa = 1")


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _read_object(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


def _resolve(repository_root: Path, value: str) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else repository_root / path).resolve()


def _fixed_starts(table: dict, base: ModelRegistry) -> tuple[InitializationSpec, ...]:
    """Require the eight M0 starts, unchanged except kappa = 1."""

    records = tuple(InitializationSpec(**record) for record in table["starts"])
    records = tuple(sorted(records, key=lambda item: item.start_id))
    base_starts = tuple(sorted(base.initializations, key=lambda item: item.start_id))
    if len(records) != len(base_starts) or len(records) != 8:
        raise ValueError("The fixed-kappa table must hold exactly the eight M0 starts")
    for fixed, source in zip(records, base_starts, strict=True):
        if fixed.start_id != source.start_id:
            raise ValueError("Fixed-kappa start IDs differ from M0")
        for name in ("w", "s0", "ell_short", "ell_long"):
            if getattr(fixed, name) != getattr(source, name):
                raise ValueError(
                    f"Start {fixed.start_id}: {name} differs from the M0 start"
                )
        if fixed.kappa != FIXED_KAPPA:
            raise ValueError(f"Start {fixed.start_id}: kappa must be exactly 1")
        if not fixed.purpose.strip():
            raise ValueError("Every start needs a nonempty purpose")
        raw = fixed.raw_tensor(lapse_max=base.lapse_max, epsilon=base.parameter_epsilon)
        if not bool(torch.all(torch.isfinite(raw))) or raw[KAPPA_INDEX].item() != 0.0:
            raise ValueError(f"Start {fixed.start_id}: raw log(kappa) must be exactly 0")
    vectors = [
        (item.w, item.s0, item.ell_short, item.ell_long) for item in records
    ]
    if len(set(vectors)) != len(vectors):
        raise ValueError("Fixed-kappa starts must stay distinct after setting kappa = 1")
    return records


def load_m0_kappa_fixed_registry(path: str | Path) -> FixedKappaRegistry:
    """Load and fully validate one fixed-kappa overlay configuration."""

    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Registry does not exist: {config_path}")
    repository_root = config_path.parent.parent
    config = _read_object(config_path)
    if set(config) != _OVERLAY_KEYS:
        raise ValueError(
            f"Fixed-kappa registry keys must be exactly {sorted(_OVERLAY_KEYS)}"
        )
    if config["model_id"] != MODEL_ID or config["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Invalid fixed-kappa model identity or schema")
    if config["kappa_mode"] != KAPPA_MODE:
        raise ValueError("kappa_mode must be 'fixed_one'")
    fixed_kappa = config["fixed_kappa"]
    if (
        isinstance(fixed_kappa, bool)
        or not isinstance(fixed_kappa, (int, float))
        or not math.isfinite(fixed_kappa)
        or float(fixed_kappa) != FIXED_KAPPA
    ):
        raise ValueError("fixed_kappa must be exactly 1")

    base_reference = config["base_registry"]
    if set(base_reference) != {"file", "sha256"}:
        raise ValueError("base_registry must give exactly file and sha256")
    base_path = (config_path.parent / base_reference["file"]).resolve()
    if _sha256(base_path) != base_reference["sha256"]:
        raise ValueError(f"Base M0 registry checksum mismatch: {base_path}")
    base = load_model_registry(base_path)
    if base.model_id != BASE_MODEL_ID or type(base) is not ModelRegistry:
        raise ValueError("The base registry must be a plain M0_sensory_v1 registry")
    if tuple(base.parameter_order) != PARAMETER_ORDER:
        raise ValueError("Unexpected M0 parameter order")

    table_reference = config["initialization_table"]
    if set(table_reference) != {"file", "sha256", "version", "count", "generation_policy"}:
        raise ValueError("initialization_table has unexpected keys")
    table_path = _resolve(repository_root, table_reference["file"])
    table_sha256 = _sha256(table_path)
    if table_sha256 != table_reference["sha256"]:
        raise ValueError(f"Fixed-kappa initialization table checksum mismatch: {table_path}")
    table = _read_object(table_path)
    if set(table) != _TABLE_KEYS:
        raise ValueError("Fixed-kappa initialization table has unexpected keys")
    if table["model_id"] != MODEL_ID:
        raise ValueError("Initialization table model_id disagrees with registry")
    if table["frozen"] is not True or table["frozen_before_validation_comparisons"] is not True:
        raise ValueError("Initialization table must be frozen")
    if table["table_version"] != table_reference["version"]:
        raise ValueError("Initialization table version disagrees with registry")
    if table["generation_policy"] != table_reference["generation_policy"]:
        raise ValueError("Initialization generation policy disagrees with registry")
    if int(table_reference["count"]) != 8:
        raise ValueError("The fixed-kappa model uses exactly eight starts")
    if tuple(table["parameter_order"]) != PARAMETER_ORDER:
        raise ValueError("Initialization parameter order disagrees with M0")
    if table["duration_unit"] != base.duration_unit or float(table["lapse_max"]) != base.lapse_max:
        raise ValueError("Initialization units/bounds disagree with M0")
    derived = table["derived_from"]
    if (
        set(derived) != {"file", "sha256"}
        or _resolve(repository_root, derived["file"]) != base.initialization_table_path.resolve()
        or derived["sha256"] != base.initialization_table_sha256
    ):
        raise ValueError("Initialization table must derive from the base M0 table")
    starts = _fixed_starts(table, base)

    inherited = {field.name: getattr(base, field.name) for field in fields(ModelRegistry)}
    inherited.update(
        model_id=MODEL_ID,
        initializations=starts,
        initialization_table_version=str(table["table_version"]),
        initialization_table_path=table_path,
        initialization_table_sha256=table_sha256,
        config_path=config_path,
    )
    return FixedKappaRegistry(
        **inherited,
        kappa_mode=KAPPA_MODE,
        fixed_kappa=FIXED_KAPPA,
        base_registry_path=base_path,
        base_registry_sha256=base_reference["sha256"],
    )
