"""Native diagnostic figures for Pure_static_block_length_v1.

The same figure families as ``pure_dynamic_block_length_v1.figures``
(psychometric, calibration, causal trajectory, block-transition- and
rare-trial-aligned belief) with the run-length panels replaced by the
three-state block belief, since this model has no run-length state.
"""

from __future__ import annotations

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


STATE_COLORS = {"N": "tab:green", "S": "tab:blue", "L": "tab:red"}


def _save_both(figure, output: Path, stem: str) -> list[str]:
    files = []
    for suffix in ("png", "pdf"):
        destination = output / f"{stem}.{suffix}"
        figure.savefig(destination, dpi=180, bbox_inches="tight")
        files.append(destination.name)
    plt.close(figure)
    return files


def generate_pure_static_block_length_diagnostic_figures(
    predictions: pd.DataFrame,
    output_directory: str | Path,
) -> dict[str, object]:
    """Generate psychometric, calibration, block-belief, and transition diagnostics."""

    required = {
        "session_id", "trial_index", "split_role", "duration_s", "choice_long",
        "category_long", "true_block", "model_evaluated", "model_probability_long",
        "model_prior_long", "model_probability_true_block",
        "model_pre_choice_probability_N", "model_pre_choice_probability_S",
        "model_pre_choice_probability_L",
    }
    if missing := required.difference(predictions.columns):
        raise KeyError(f"Pure_static_block_length diagnostics missing columns: {sorted(missing)}")
    output = Path(output_directory).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    files: dict[str, list[str]] = {}
    data = predictions.copy()
    valid = data.loc[data.model_evaluated.astype(bool)].copy()

    valid["duration_bin"] = valid.duration_s.round(3)
    psychometric = valid.groupby(["split_role", "duration_bin"], observed=False).agg(
        n=("choice_long", "size"), observed_long=("choice_long", "mean"),
        predicted_long=("model_probability_long", "mean"),
    ).reset_index()
    psychometric.to_csv(output / "pure_static_block_length_psychometric.csv", index=False)
    figure, axis = plt.subplots(figsize=(7, 5))
    for role, frame in psychometric.groupby("split_role", observed=False):
        axis.plot(frame.duration_bin, frame.observed_long, "o", alpha=.55, label=f"mouse {role}")
        axis.plot(frame.duration_bin, frame.predicted_long, "-", label=f"Pure_static {role}")
    axis.set(xlabel="duration (s)", ylabel="P(long)", ylim=(0, 1), title="Pure_static_block_length psychometric fit")
    axis.legend(frameon=False)
    files["psychometric"] = _save_both(figure, output, "pure_static_block_length_psychometric")

    valid["calibration_bin"] = pd.cut(valid.model_probability_long, np.linspace(0, 1, 11), include_lowest=True)
    calibration = valid.groupby(["split_role", "calibration_bin"], observed=False).agg(
        mean_predicted=("model_probability_long", "mean"), observed_long=("choice_long", "mean"), n=("choice_long", "size"),
    ).dropna().reset_index()
    calibration.to_csv(output / "pure_static_block_length_calibration.csv", index=False)
    figure, axis = plt.subplots(figsize=(6, 6))
    axis.plot([0, 1], [0, 1], "k--")
    for role, frame in calibration.groupby("split_role", observed=False):
        axis.plot(frame.mean_predicted, frame.observed_long, "o-", label=role)
    axis.set(xlabel="Predicted P(long)", ylabel="Observed long rate", xlim=(0, 1), ylim=(0, 1), title="Pure_static_block_length calibration")
    axis.legend(frameon=False)
    files["calibration"] = _save_both(figure, output, "pure_static_block_length_calibration")

    example_id = str(data.session_id.iloc[0])
    example = data.loc[data.session_id.astype(str).eq(example_id)].sort_values("trial_index")
    trial = example.trial_index.to_numpy()
    figure, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(trial, example.model_prior_long, color="black")
    axes[0].set(ylabel="prior long", ylim=(0, 1))
    for state, color in STATE_COLORS.items():
        axes[1].plot(trial, example[f"model_pre_choice_probability_{state}"], color=color, label=f"P({state})")
    axes[1].set(xlabel="trial", ylabel="pre-choice block belief", ylim=(0, 1))
    axes[1].legend(frameon=False)
    figure.suptitle(f"Pure_static_block_length causal trajectory: {example_id}")
    files["causal_trajectory"] = _save_both(figure, output, "pure_static_block_length_causal_trajectory")

    records = []
    rare_records = []
    for session_id, frame in data.groupby("session_id", sort=False, observed=False):
        frame = frame.sort_values("trial_index").reset_index(drop=True)
        switches = np.flatnonzero(frame.true_block.ne(frame.true_block.shift()).to_numpy())[1:]
        rare = np.flatnonzero((
            (frame.true_block.eq("S") & frame.category_long.eq(1))
            | (frame.true_block.eq("L") & frame.category_long.eq(0))
        ).to_numpy())
        for destination, events, window in ((records, switches, 10), (rare_records, rare, 3)):
            for event, center in enumerate(events):
                for index in range(max(0, center - window), min(len(frame), center + window + 1)):
                    destination.append({
                        "session_id": session_id, "event": event, "relative_trial": index - center,
                        "prior_long": frame.loc[index, "model_prior_long"],
                        "probability_true_block": frame.loc[index, "model_probability_true_block"],
                    })
    for label, event_records in (("block_transition", records), ("rare_trial", rare_records)):
        table = pd.DataFrame(event_records)
        if table.empty:
            continue
        summary = table.groupby("relative_trial", observed=False).agg(
            prior_long=("prior_long", "mean"),
            probability_true_block=("probability_true_block", "mean"),
            n=("event", "size"),
        ).reset_index()
        summary.to_csv(output / f"pure_static_block_length_{label}_aligned.csv", index=False)
        figure, axes = plt.subplots(1, 2, figsize=(9, 4))
        for axis, column in zip(axes, ("prior_long", "probability_true_block"), strict=True):
            axis.plot(summary.relative_trial, summary[column])
            axis.axvline(0, color="black", ls="--")
            axis.set(xlabel="relative trial", ylabel=column, ylim=(0, 1))
        files[f"{label}_aligned"] = _save_both(figure, output, f"pure_static_block_length_{label}_aligned")

    manifest = {"model_id": "Pure_static_block_length_v1", "files": files}
    (output / "pure_static_block_length_figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def generate_pure_static_block_length_identifiability_figure(
    surface: pd.DataFrame,
    output_directory: str | Path,
) -> dict[str, object]:
    """Save the ``(ah,delta0)`` slice as CSV plus a heatmap with the fitted point marked."""

    required = {"ah", "delta0", "delta_mean_nll_from_grid_minimum", "fitted_ah", "fitted_delta0"}
    if missing := required.difference(surface.columns):
        raise KeyError(f"Pure_static_block_length identifiability surface missing columns: {sorted(missing)}")
    output = Path(output_directory).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    surface.to_csv(output / "identifiability_ah_delta0.csv", index=False)
    table = surface.pivot(index="delta0", columns="ah", values="delta_mean_nll_from_grid_minimum")
    figure, axis = plt.subplots(figsize=(7, 5))
    image = axis.imshow(
        table.to_numpy(), origin="lower", aspect="auto",
        extent=[table.columns.min(), table.columns.max(), table.index.min(), table.index.max()],
    )
    axis.scatter([float(surface.fitted_ah.iloc[0])], [float(surface.fitted_delta0.iloc[0])], color="white", marker="x", label="fit")
    axis.axhline(float(np.log(4.0)), color="white", ls=":", label="delta0 = log(4)")
    axis.set(
        xlabel="ah", ylabel="delta0", title="Pure_static_block_length post-fit identifiability",
        xlim=(table.columns.min(), table.columns.max()), ylim=(table.index.min(), table.index.max()),
    )
    axis.legend(frameon=False, loc="upper right")
    figure.colorbar(image, ax=axis, label="mean NLL above grid minimum")
    files = {"csv": ["identifiability_ah_delta0.csv"], "figure": _save_both(figure, output, "pure_static_block_length_identifiability_ah_delta0")}
    return {"model_id": "Pure_static_block_length_v1", "files": files}
