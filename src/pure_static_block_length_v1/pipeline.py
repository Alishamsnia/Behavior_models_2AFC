"""Data preparation for Pure_static_block_length_v1.

Delegates entirely to M2's own (model-agnostic) data-prep function via the
proxied ``source_m2_registry`` -- the session-data contract is identical to
M2_hmm_static_v1's, so there is nothing model-specific to prepare here.
Mirrors ``pure_dynamic_block_length_v1/pipeline.py``.
"""

from __future__ import annotations

from pathlib import Path

from m0_sensory_v1.pipeline import PreparedFitData, prepare_registered_m2_fit_data

from .registry import PureStaticBlockLengthRegistry


def prepare_registered_pure_static_block_length_fit_data(
    raw_data_root: str | Path,
    registry: PureStaticBlockLengthRegistry,
) -> PreparedFitData:
    """Prepare train/validation timelines via M2's own data-prep function."""

    if registry.model_id != "Pure_static_block_length_v1":
        raise ValueError(
            "prepare_registered_pure_static_block_length_fit_data requires a "
            "Pure_static_block_length_v1 registry"
        )
    return prepare_registered_m2_fit_data(raw_data_root, registry.source_m2_registry)
