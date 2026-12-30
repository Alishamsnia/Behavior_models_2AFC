"""M5 trial exports and lightweight pairwise weight-transfer diagnostics."""

from itertools import combinations
from dataclasses import replace

import numpy as np
import pandas as pd
import torch

from m0_sensory_v1.model.m1_session import m1_session_trials_from_frame

from .model import histories, readout
from .parameters import Checkpoint, validate_checkpoint_mode


def predictions_for_frames(frames, checkpoint, registry):
    """Evaluate independent full sessions after training, preserving split roles.

    This function permits test prediction but performs no fitting or model
    selection. All history updates use actual past choices/category feedback.
    """
    validate_checkpoint_mode(checkpoint, registry.model_settings.kappa_mode)
    raw, weights = checkpoint.raw_tensor(), checkpoint.weight_tensor()
    outputs = []
    with torch.no_grad():
        from .parameters import decode
        p = decode(raw, lapse_max=registry.model_settings.lapse_max,
                   epsilon=registry.model_settings.parameter_epsilon)
        for frame in frames:
            frame = frame.sort_values("trial_index").reset_index(drop=True).copy()
            if frame["split_role"].nunique() != 1 or frame["session_id"].nunique() != 1:
                raise ValueError("M5 export requires one complete session and role per frame")
            session = m1_session_trials_from_frame(frame, split_role=str(frame["split_role"].iloc[0]))
            state = histories(session, p, registry.model_settings)
            result = readout(session, p, weights, state, registry.sensory.task_moments,
                             registry.model_settings, mode=checkpoint.mode)
            fields = {"model_probability_long": "probability_long",
                      "model_non_lapse_probability_long": "non_lapse_probability_long",
                      "model_prior_long": "prior_long",
                      "per_trial_negative_log_likelihood": "per_trial_nll",
                      "model_evaluated": "valid_mask",
                      "model_decision_lower_boundary_s": "lower_boundary_s",
                      "model_decision_upper_boundary_s": "upper_boundary_s",
                      "model_sensory_sd_s": "sensory_sd_s"}
            for column, key in fields.items():
                frame[column] = result[key].numpy()
            frame["model_decision_regime"] = result["decision_regime"]
            for name in ("action", "wsls", "dynamic", "tail", "normalization_error"):
                frame["model_"+name+"_history" if name in {"action", "wsls", "dynamic"}
                      else "model_dynamic_"+name] = getattr(state, name).numpy()
            frame["model_action_updated"] = (torch.isfinite(session.choice_long) &
                                               ((session.choice_long == 0) | (session.choice_long == 1))).numpy()
            frame["model_feedback_updated"] = session.feedback_valid.numpy()
            category, observed = frame["category_long"].to_numpy(float), frame["choice_long"].to_numpy(float)
            probability = frame["model_probability_long"].to_numpy(float)
            evaluated = result["valid_mask"].numpy()
            frame["mouse_correct"] = np.where(evaluated, (category == observed).astype(float), np.nan)
            frame["model_probability_correct"] = np.where(category == 1, probability, 1-probability)
            frame["model_choice_long"] = np.where(evaluated, (probability >= .5).astype(float), np.nan)
            frame["model_choice_correct"] = np.where(evaluated,
                (frame["model_choice_long"].to_numpy(float) == category).astype(float), np.nan)
            frame["model_id"] = registry.model_id
            if checkpoint.kappa_mode == "fixed_one":
                frame["model_kappa_mode"] = checkpoint.kappa_mode
                frame["model_kappa_fixed"] = True
            for name, value in zip(("w", "s0", "ell_short", "ell_long", "kappa",
                                    "action_logit", "wsls_logit", "ah", "delta0", "bh"),
                                   p.as_tensor().tolist(), strict=True):
                frame["fitted_"+name] = value
            frame["fitted_alpha_action"] = float(p.alpha_action)
            frame["fitted_alpha_wsls"] = float(p.alpha_wsls)
            frame["fitted_weight_action"], frame["fitted_weight_wsls"] = checkpoint.weights
            frame["fitted_weight_dynamic"] = 1-sum(checkpoint.weights)
            frame["model_history_parameters_active"] = checkpoint.mode != "sensory_only"
            if checkpoint.mode == "sensory_only":
                for column in ("action_logit", "wsls_logit", "ah", "delta0", "bh",
                               "alpha_action", "alpha_wsls", "weight_action", "weight_wsls", "weight_dynamic"):
                    frame["fitted_"+column] = np.nan
            frame["model_reference_mode"] = checkpoint.mode
            outputs.append(frame)
    return pd.concat(outputs, ignore_index=True)


def allocation_diagnostics(objective, checkpoint, *, divisions=10):
    """Fixed-parameter diagnostics, explicitly not profile likelihood/confidence.

    Transfer weight between each pair while retaining the third weight. Save
    trajectory differences and correlations over training trials only. No
    component is penalized or forced to decorrelate; no diagnostic selects a fit.
    """
    validate_checkpoint_mode(checkpoint, getattr(getattr(objective, "settings", None), "kappa_mode", "free"))
    if checkpoint.mode == "sensory_only":
        return {"method": "not_applicable", "scope": "training_timeline",
                "reference_mode": checkpoint.mode, "pairs": [],
                "reason": "sensory_only_has_no_active_history_allocation"}, pd.DataFrame(
                    columns=["first", "second", "fraction_to_first", "weight_action",
                             "weight_wsls", "weight_dynamic", "mean_nll"])
    cache = objective.cache(checkpoint.raw_tensor())
    names = ("action", "wsls", "dynamic")
    values = {name: torch.cat([getattr(h, name) for h in cache]).numpy() for name in names}
    weights = np.array([*checkpoint.weights, 1-sum(checkpoint.weights)])
    pairwise, transfers = [], []
    with torch.no_grad():
        for i, j in combinations(range(3), 2):
            left, right = values[names[i]], values[names[j]]
            correlation = (float(np.corrcoef(left, right)[0, 1])
                           if np.std(left) > 0 and np.std(right) > 0 else None)
            if correlation is not None and not np.isfinite(correlation):
                correlation = None
            pairwise.append({"first": names[i], "second": names[j],
                             "correlation": correlation,
                             "rms_prior_difference": float(np.sqrt(np.mean((left-right)**2))),
                             "maximum_prior_difference": float(np.max(np.abs(left-right)))})
            mass = weights[i]+weights[j]
            for fraction in np.linspace(0, 1, divisions+1):
                candidate = weights.copy()
                candidate[i], candidate[j] = mass*fraction, mass*(1-fraction)
                # Keep the explicit third weight fixed up to machine roundoff.
                direct = candidate[:2]
                if direct.sum() > 1 and direct.sum() <= 1+1e-12:
                    direct[1] = 1-direct[0]
                point = replace(checkpoint, weights=tuple(direct))
                loss, _ = objective.evaluate(point.raw_tensor(), point.weight_tensor(),
                                             cache=cache, mode=point.mode)
                transfers.append({"first": names[i], "second": names[j],
                                  "fraction_to_first": float(fraction),
                                  "weight_action": point.weights[0], "weight_wsls": point.weights[1],
                                  "weight_dynamic": 1-sum(point.weights), "mean_nll": float(loss)})
    return {"method": "fixed_parameter_weight_transfers_not_profile_likelihood",
            "scope": "training_timeline", "reference_mode": checkpoint.mode,
            "pairs": pairwise}, pd.DataFrame(transfers)


def parameter_history(result, registry):
    """Export all evaluated combinations, not independently selected blocks."""
    from .parameters import decode
    rows = []
    for visit_index, visit in enumerate(result["visits"]):
        for index, event in enumerate(visit.get("events", [])):
            checkpoint = Checkpoint.from_dict(event["checkpoint"])
            validate_checkpoint_mode(checkpoint, registry.model_settings.kappa_mode)
            p = decode(checkpoint.raw_tensor(), lapse_max=registry.model_settings.lapse_max,
                       epsilon=registry.model_settings.parameter_epsilon)
            row = {"visit": visit_index, "cycle": visit["cycle"], "block": visit["block"],
                   "evaluation": index, "mean_nll": event["mean_nll"],
                   "eligible": event["eligible"], "improved": event["improved"],
                   "weight_action": checkpoint.weights[0], "weight_wsls": checkpoint.weights[1],
                   "weight_dynamic": 1-sum(checkpoint.weights),
                   "alpha_action": float(p.alpha_action), "alpha_wsls": float(p.alpha_wsls)}
            row.update(dict(zip(("w", "s0", "ell_short", "ell_long", "kappa",
                                 "action_logit", "wsls_logit", "ah", "delta0", "bh"),
                                p.as_tensor().tolist(), strict=True)))
            rows.append(row)
    columns = ["visit", "cycle", "block", "evaluation", "mean_nll", "eligible", "improved",
               "weight_action", "weight_wsls", "weight_dynamic", "alpha_action", "alpha_wsls",
               "w", "s0", "ell_short", "ell_long", "kappa", "action_logit", "wsls_logit",
               "ah", "delta0", "bh"]
    return pd.DataFrame(rows, columns=columns)
