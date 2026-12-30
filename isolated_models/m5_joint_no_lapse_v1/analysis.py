"""Trial exports and parameter history; same columns as the full model.

The full-M5 export functions decode with the full-M5 decoder, which would
read the removed-lapse sentinel as a real lapse. These copies decode with
the lapse-removed decoder and add the lapse-mode columns. The weight-transfer
diagnostics only call the objective, so the full-M5 function is reused.
"""

import numpy as np
import pandas as pd
import torch

from m0_sensory_v1.model.m1_session import m1_session_trials_from_frame
from m5_joint_history_v1.analysis import allocation_diagnostics  # noqa: F401  (re-exported)
from m5_joint_history_v1.model import histories, readout
from m5_joint_history_v1.parameters import Checkpoint

from .fit import check_checkpoint
from .parameters import decode, removed_lapses

SCIENTIFIC_NAMES = ("w", "s0", "ell_short", "ell_long", "kappa",
                    "action_logit", "wsls_logit", "ah", "delta0", "bh")


def _decode(checkpoint, registry):
    settings = registry.model_settings
    return decode(checkpoint.raw_tensor(), settings.lapse_mode, lapse_max=settings.lapse_max,
                  epsilon=settings.parameter_epsilon)


class _Checker:
    """Minimal objective stand-in so exports share the fit's checkpoint check."""

    def __init__(self, settings):
        self.settings = settings


def predictions_for_frames(frames, checkpoint, registry):
    """Evaluate independent full sessions after training (no fitting here)."""
    check_checkpoint(_Checker(registry.model_settings), checkpoint)
    if checkpoint.mode != "joint":
        raise ValueError("Lapse-removed M5 exports require a joint checkpoint")
    weights = checkpoint.weight_tensor()
    outputs = []
    with torch.no_grad():
        p = _decode(checkpoint, registry)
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
            frame["model_lapse_mode"] = registry.lapse_mode
            frame["model_removed_lapses"] = "+".join(removed_lapses(registry.lapse_mode))
            for name, value in zip(SCIENTIFIC_NAMES, p.as_tensor().tolist(), strict=True):
                frame["fitted_"+name] = value
            frame["fitted_alpha_action"] = float(p.alpha_action)
            frame["fitted_alpha_wsls"] = float(p.alpha_wsls)
            frame["fitted_weight_action"], frame["fitted_weight_wsls"] = checkpoint.weights
            frame["fitted_weight_dynamic"] = 1-sum(checkpoint.weights)
            frame["model_history_parameters_active"] = True
            frame["model_reference_mode"] = checkpoint.mode
            outputs.append(frame)
    return pd.concat(outputs, ignore_index=True)


def parameter_history(result, registry):
    """Every evaluated combination, decoded with the removed lapse(s) at zero."""
    rows = []
    checker = _Checker(registry.model_settings)
    for visit_index, visit in enumerate(result["visits"]):
        for index, event in enumerate(visit.get("events", [])):
            checkpoint = Checkpoint.from_dict(event["checkpoint"])
            check_checkpoint(checker, checkpoint)
            p = _decode(checkpoint, registry)
            row = {"visit": visit_index, "cycle": visit["cycle"], "block": visit["block"],
                   "evaluation": index, "mean_nll": event["mean_nll"],
                   "eligible": event["eligible"], "improved": event["improved"],
                   "weight_action": checkpoint.weights[0], "weight_wsls": checkpoint.weights[1],
                   "weight_dynamic": 1-sum(checkpoint.weights),
                   "alpha_action": float(p.alpha_action), "alpha_wsls": float(p.alpha_wsls)}
            row.update(dict(zip(SCIENTIFIC_NAMES, p.as_tensor().tolist(), strict=True)))
            rows.append(row)
    columns = ["visit", "cycle", "block", "evaluation", "mean_nll", "eligible", "improved",
               "weight_action", "weight_wsls", "weight_dynamic", "alpha_action", "alpha_wsls",
               *SCIENTIFIC_NAMES]
    return pd.DataFrame(rows, columns=columns)


def clamp_diagnostics(predictions, registry):
    """Training trials whose probability hit the log clamp (more likely without a lapse)."""
    epsilon = registry.model_settings.log_probability_epsilon
    rows = predictions.loc[predictions["split_role"].eq("train") & predictions["model_evaluated"].astype(bool)]
    p = rows["model_probability_long"].to_numpy(float)
    observed = rows["choice_long"].to_numpy(float)
    chosen = np.where(observed == 1, p, 1-p)
    return {"log_probability_epsilon": epsilon,
            "training_trials": int(len(rows)),
            "chosen_probability_below_epsilon": int(np.sum(chosen < epsilon)),
            "probability_outside_clamp": int(np.sum((p < epsilon) | (p > 1-epsilon))),
            "minimum_chosen_probability": float(chosen.min()) if len(chosen) else None}
