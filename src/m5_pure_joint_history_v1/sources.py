"""Read-only source-fit loading, training-row matching and exact nesting audit."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .parameters import Checkpoint
from .registry import SOURCE_IDS


@dataclass(frozen=True)
class SourceFit:
    name: str
    raw: tuple[float, ...]
    mean_nll: float
    converged: bool
    predictions: pd.DataFrame
    provenance: dict


def file_sha256(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _json(path):
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return data


def load_window_sources(source_root, prepared, window, registry):
    """Accept only each exact saved winner on exactly the current train rows.

    Missing source files, mismatched scope, numerical exceptions or prediction
    disagreements are hard errors. Completed finite unconverged winners follow
    the explicit user-selected policy and retain their status in provenance.
    Saved CSV training rows supply a data audit even for older manifests that
    predate raw-data checksums. No validation/test predictions select parameters.
    """
    expected = pd.concat([prepared.frame(s, "full", "train")
                          for s in window.training_session_ids], ignore_index=True)
    keys = ["session_id", "trial_index"]
    expected = expected.sort_values(keys).reset_index(drop=True)
    fits = {}
    for name, model_id in SOURCE_IDS.items():
        directory = (Path(source_root) / model_id / prepared.mouse_id /
                     "full_session_matched_v1" / window.directory_name)
        manifest_path = directory / "window_manifest.json"
        result_path = directory / "fit_result.json"
        prediction_path = directory / "trial_predictions.csv"
        manifest, summary = _json(manifest_path), _json(result_path)
        for key, expected_value in {"status": "complete", "workflow": "full_session_matched",
                                    "model_id": model_id, "mouse_id": prepared.mouse_id,
                                    "rolling_test_scope": "full_session", **window.as_dict()}.items():
            if manifest.get(key) != expected_value:
                raise ValueError(f"Source {name} has mismatched {key}: {manifest_path}")
        winner = summary.get("winner_start_id")
        matches = [r for r in summary.get("runs", []) if r.get("start_id") == winner]
        if winner is None or len(matches) != 1:
            raise ValueError(f"Source {name} has no unique saved winner")
        run = matches[0]
        for key, expected_value in (("training_session_ids", list(window.training_session_ids)),
                                    ("validation_session_ids", list(window.validation_session_ids))):
            if key in run and run[key] != expected_value:
                raise ValueError(f"Source {name} saved run has mismatched {key}")
        if summary.get("model_id") != model_id or summary.get("mouse_id") != prepared.mouse_id:
            raise ValueError(f"Source {name} result identity mismatch")
        if run.get("exception_message") is not None:
            raise ValueError(f"Source {name} records an optimization exception")
        if run.get("registry_config_sha256") != file_sha256(registry.sources[name].config_path):
            raise ValueError(f"Source {name} registry checksum mismatch")
        if not run.get("converged", False) and registry.unconverged_source_policy == "reject":
            raise ValueError(f"Source {name} winner is unconverged")
        raw = np.asarray(run["best_raw_parameters"], dtype=float)
        size = {"action": 3, "wsls": 3, "dynamic": 5}[name]
        if raw.shape != (size,) or not np.isfinite(raw).all():
            raise ValueError(f"Invalid saved {name} parameters")
        score = float(run["recalculated_best_training_mean_nll"])
        if not np.isfinite(score):
            raise ValueError(f"Source {name} NLL is non-finite")
        predictions = pd.read_csv(prediction_path)
        predictions = predictions.loc[predictions["split_role"].eq("train")].sort_values(keys).reset_index(drop=True)
        if predictions.duplicated(keys).any() or expected.duplicated(keys).any():
            raise ValueError("Duplicate training trial identifiers")
        # Canonical preparation uses pandas nullable integer/string dtypes;
        # CSV reload uses ordinary numpy/object dtypes. Identity is the value,
        # not the pandas storage dtype.
        same_ids = (len(predictions) == len(expected)
                    and np.array_equal(predictions["session_id"].astype(str).to_numpy(),
                                       expected["session_id"].astype(str).to_numpy())
                    and np.array_equal(predictions["trial_index"].to_numpy(float),
                                       expected["trial_index"].to_numpy(float)))
        if not same_ids:
            raise ValueError(f"Source {name} has different training trial identities")
        for column in ("duration_s", "choice_long", "category_long", "feedback_valid"):
            if not np.allclose(predictions[column].to_numpy(float), expected[column].to_numpy(float),
                               atol=1e-12, rtol=0, equal_nan=True):
                raise ValueError(f"Source {name} training {column} differs")
        if "source_sha256" not in predictions or not np.array_equal(
                predictions["source_sha256"].astype(str).to_numpy(),
                expected["source_sha256"].astype(str).to_numpy()):
            raise ValueError(f"Source {name} raw data checksum differs")
        settings = registry.model_settings
        source_raw = torch.tensor(raw, dtype=torch.float64)
        # Decode with existing source transforms and compare the scientific
        # vector stored in the manifest; this also checks logit interpretation.
        from extended_action_v1.parameters import decode_extended_action_raw_parameters
        from extended_wsls_v1.parameters import decode_extended_wsls_raw_parameters
        from pure_dynamic_block_length_v1.parameters import decode_pure_dynamic_block_length_raw_parameters
        decoders = {"action": decode_extended_action_raw_parameters,
                    "wsls": decode_extended_wsls_raw_parameters,
                    "dynamic": decode_pure_dynamic_block_length_raw_parameters}
        decoded = decoders[name](source_raw, lapse_max=settings.lapse_max,
                                epsilon=settings.parameter_epsilon).as_tensor()
        for stored in (run.get("best_constrained_parameters"), manifest.get("winner_best_constrained_parameters")):
            if stored is None or not np.allclose(decoded.numpy(), stored, atol=1e-10, rtol=1e-10):
                raise ValueError(f"Source {name} raw/scientific parameter mismatch")
        provenance = {"model_id": model_id, "winner_start_id": winner,
                      "converged": bool(run.get("converged", False)),
                      "warning": None if run.get("converged", False) else "finite_unconverged_source_used",
                      "saved_training_mean_nll": score,
                      "files": {str(p.resolve()): file_sha256(p) for p in
                                (manifest_path, result_path, prediction_path, registry.sources[name].config_path)}}
        fits[name] = SourceFit(name, tuple(raw.tolist()), score,
                               bool(run.get("converged", False)), predictions, provenance)
    return fits


def assemble_and_embed(fits):
    """Three lapse pairs share the same history donors; protect exact corners.

    Lapses and source coordinates are copied in raw space, preserving even
    saturated fitted rates without decoding/re-encoding them.
    """
    history = (fits["action"].raw[2], fits["wsls"].raw[2], *fits["dynamic"].raw[2:])
    initializations, references = {}, {}
    for name, weights in (("action", (1., 0.)), ("wsls", (0., 1.)), ("dynamic", (0., 0.))):
        raw = (*fits[name].raw[:2], *history)
        initializations[name] = Checkpoint(tuple(raw), (1/3, 1/3))
        references[name] = Checkpoint(tuple(raw), weights)
    return initializations, references


def verify_embeddings(objective, references, fits, *, tolerance=1e-9):
    """Verify source predictions and total NLL, not just a theoretical nesting."""
    records = {}
    for name, checkpoint in references.items():
        with torch.no_grad():
            loss, results = objective.evaluate(checkpoint.raw_tensor(), checkpoint.weight_tensor(),
                                               mode=checkpoint.mode)
        saved = fits[name].predictions
        maximum = 0.
        for session, result in zip(objective.sessions, results, strict=True):
            rows = saved.loc[saved["session_id"].eq(session.session_id)].sort_values("trial_index")
            if not np.array_equal(rows["model_evaluated"].to_numpy(), result["valid_mask"].numpy()):
                raise ValueError(f"Source {name} boundary likelihood mask mismatch")
            expected = rows["model_probability_long"].to_numpy(float)
            actual = result["probability_long"].numpy()
            if not np.allclose(actual, expected, atol=tolerance, rtol=0, equal_nan=True):
                raise ValueError(f"Source {name} boundary predictions do not reproduce saved fit")
            finite = np.isfinite(actual)
            if finite.any():
                maximum = max(maximum, float(np.max(np.abs(actual[finite]-expected[finite]))))
        difference = abs(float(loss)-fits[name].mean_nll)
        if difference > tolerance:
            raise ValueError(f"Source {name} boundary training NLL mismatch: {difference}")
        records[name] = {"recalculated_mean_nll": float(loss), "nll_absolute_difference": difference,
                         "maximum_prediction_difference": maximum, "passed": True}
    return records
