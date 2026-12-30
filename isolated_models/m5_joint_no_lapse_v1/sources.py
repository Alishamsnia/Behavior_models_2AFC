"""Initialization from the four saved donors, lapse removed, plus its audit.

The saved donors are loaded with the unchanged full-M5 loader and are first
replayed exactly under the parent full-M5 objective (lapses intact). The
lapse-removed points are then checked trial by trial against that parent:
on a removed category the prediction must equal the parent's non-lapse
probability q, on a kept category the parent's full prediction. The NLLs of
the lapse-removed donor corners are diagnostics only; nothing here selects
parameters or sets a floor on the fit.
"""

import torch

from m5_joint_history_v1.model import Objective as FullObjective, valid_mask
from m5_joint_history_v1.sources import assemble_and_embed, verify_embeddings

from .parameters import project_checkpoint, removed_categories


def assemble(fits, lapse_mode):
    """Full-M5 joint start and donor corners, then the removed lapse(s) dropped."""
    initial, corners = assemble_and_embed(fits, include_sensory=True)
    return (project_checkpoint(initial, lapse_mode),
            {name: project_checkpoint(point, lapse_mode) for name, point in corners.items()},
            initial, corners)


def audit_initialization(objective, fits, *, tolerance):
    """Exact donor replay, then exact lapse-removal equivalence of every start point."""
    mode = objective.settings.lapse_mode
    parent = FullObjective(objective.sessions, objective.moments, objective.settings.full_settings())
    initial, corners, full_initial, full_corners = assemble(fits, mode)
    donor_audit = verify_embeddings(parent, full_corners, fits, tolerance=tolerance)
    removed = removed_categories(mode)
    points = {"joint_start": (initial, full_initial),
              **{name: (corners[name], full_corners[name]) for name in corners}}
    records = {}
    for name, (point, full_point) in points.items():
        with torch.no_grad():
            loss, results = objective.evaluate(point.raw_tensor(), point.weight_tensor(), mode=point.mode)
            parent_loss, parent_results = parent.evaluate(
                full_point.raw_tensor(), full_point.weight_tensor(), mode=full_point.mode)
        maximum = 0.0
        for session, actual, reference in zip(objective.sessions, results, parent_results, strict=True):
            mask = valid_mask(session)
            category = session.category_long[mask]
            removed_rows = torch.zeros_like(category, dtype=torch.bool)
            for code in removed:
                removed_rows |= category == code
            expected = torch.where(removed_rows, reference["non_lapse_probability_long"][mask],
                                   reference["probability_long"][mask])
            got = actual["probability_long"][mask]
            if not torch.allclose(got, expected, atol=tolerance, rtol=0):
                raise ValueError(f"Lapse-removed {name} does not equal the parent readout")
            if not torch.allclose(actual["non_lapse_probability_long"][mask],
                                  reference["non_lapse_probability_long"][mask], atol=tolerance, rtol=0):
                raise ValueError(f"Lapse-removed {name} changed the non-lapse probability")
            if got.numel():
                maximum = max(maximum, float((got-expected).abs().max()))
        records[name] = {
            "weights": list(point.weights), "mode": point.mode,
            "with_lapse_training_mean_nll": float(parent_loss),
            "lapse_removed_training_mean_nll": float(loss),
            "maximum_prediction_difference_vs_parent_rule": maximum,
            "used_as_floor": False, "passed": True,
        }
        if name in fits:
            records[name]["saved_donor_training_mean_nll"] = fits[name].mean_nll
    return initial, donor_audit, {"lapse_mode": mode, "removed_categories": list(removed),
                                  "scope": "diagnostic_only_no_reference_guarantee",
                                  "points": records}
