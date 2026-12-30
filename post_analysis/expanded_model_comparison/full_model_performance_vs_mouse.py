"""Neutral / Common / Rare performance, mouse vs full model, pooled across mice on the test sessions.

One single-page PDF per expanded-comparison model, in that model's folder under
pooled/full_model_test_sessions/, plus performance_vs_mouse_stats_all_models.csv in the parent folder.

Conditions follow condition_mask ("Neutral", "Common", "Rare") and grand_stats in
raw_behavior_by_winner/performance_pooled_grand_average.ipynb: all evaluated trials count (neutral-block
warm-up trials included, no first-trials-of-block exclusion), the point is the mean of session means
and the error bar is the SEM across sessions. The model's value is its P(correct) on the same trials.

Test: one paired mouse-minus-model value per session, moving-block bootstrap drawn within each mouse
(block_bootstrap_figures / fig25_pooled: L=5, B=50,000, two-sided tail p-values), because models of
neighbouring test sessions share training sessions. Stars show Holm-adjusted p across the six
comparisons of that model. The CSV also holds the notebook's Wilcoxon signed-rank test as a sensitivity
check; it treats sessions as independent.

Run from the repo root:  python -m post_analysis.expanded_model_comparison.full_model_performance_vs_mouse
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import wilcoxon

from post_analysis.expanded_model_comparison.block_bootstrap_figures import (
    DEFAULT_PRIMARY_LENGTH,
    DEFAULT_REPLICATES,
    _holm_adjust,
    _sampled_means,
)
from post_analysis.expanded_model_comparison.config import MODEL_BY_ID, MODEL_ORDER, has_sensory_term
from post_analysis.expanded_model_comparison.full_model_test_sessions import (
    OUT_ROOT,
    SUBJECTS,
    load_subject,
    valid_trials,
)

CONDITIONS = ("Neutral", "Common", "Rare")
CONDITION_COLORS = {"Neutral": "black", "Common": "#5BC4B0", "Rare": "#F08A24"}
CATEGORIES = (("Short", 0, "#0F9D58"), ("Long", 1, "#5B4F8F"))
# x offsets inside a condition: mouse and model of one trial type sit next to each other.
X_MOUSE = {"Short": -0.31, "Long": 0.08}
X_MODEL = {"Short": -0.08, "Long": 0.31}
SHARED_YLIM_PAD = 0.012
BRACKET_GAP = 0.010
BRACKET_TIP = 0.004


def significance_label(p: float) -> str:
    """Performance-notebook thresholds. No "****": with B=50,000 and Holm over 6, the smallest possible p is 0.00024."""
    for threshold, label in ((0.001, "***"), (0.01, "**"), (0.05, "*")):
        if p < threshold:
            return label
    return "ns"


def session_table(model_id: str) -> pd.DataFrame:
    """Rows: chronological sessions per mouse. One mouse and one model value per condition cell."""
    frames = []
    for subject in SUBJECTS:
        df = load_subject(MODEL_BY_ID[model_id], subject)
        frames.append(df[valid_trials(df)])
    df = pd.concat(frames, ignore_index=True)
    common = (df.true_block.eq("S") & df.category_long.eq(0)) | (df.true_block.eq("L") & df.category_long.eq(1))
    df["condition"] = np.select([df.true_block.eq("N"), common], ["Neutral", "Common"], "Rare")
    df["mouse"] = (df.choice_long == df.category_long).astype(float)
    df["model"] = np.where(df.category_long.eq(1), df.p_full, 1 - df.p_full)
    return (df.groupby(["subject", "window_id", "session_id", "condition", "category_long"], sort=True)
            .agg(mouse=("mouse", "mean"), model=("model", "mean"), trials=("mouse", "size")).reset_index())


def compute_stats(model_id: str) -> pd.DataFrame:
    table = session_table(model_id)
    order = table[["subject", "window_id", "session_id"]].drop_duplicates()
    strata = tuple(order.groupby("subject").size().reindex(SUBJECTS))
    cells = [(c, name, value) for c in CONDITIONS for name, value, _ in CATEGORIES]
    differences = np.empty((len(order), len(cells)))
    rows = []
    for j, (condition, name, value) in enumerate(cells):
        cell = order.merge(table[table.condition.eq(condition) & table.category_long.eq(value)],
                           on=["subject", "window_id", "session_id"], how="left", validate="one_to_one")
        if cell.mouse.isna().any():
            raise ValueError(f"{model_id}: a session has no {condition}/{name} trials; the paired bootstrap needs all")
        difference = (cell.mouse - cell.model).to_numpy()
        differences[:, j] = difference
        rows.append(dict(model_id=model_id, model_label=MODEL_BY_ID[model_id].label, condition=condition, trial_type=name,
                         sessions=len(cell), trials=int(cell.trials.sum()), mouse_mean=cell.mouse.mean(),
                         mouse_sem=cell.mouse.sem(), model_mean=cell.model.mean(), model_sem=cell.model.sem(),
                         mouse_minus_model=difference.mean(), wilcoxon_p=wilcoxon(cell.mouse, cell.model).pvalue))
    sampled = _sampled_means(differences, DEFAULT_PRIMARY_LENGTH, DEFAULT_REPLICATES, strata)
    low, high = np.quantile(sampled, [0.025, 0.975], axis=0)
    tails = np.minimum((sampled <= 0).sum(axis=0), (sampled >= 0).sum(axis=0))
    raw = np.minimum(1.0, 2 * (tails + 1) / (DEFAULT_REPLICATES + 1))
    stats = pd.DataFrame(rows)
    stats["ci95_low"], stats["ci95_high"], stats["bootstrap_p"] = low, high, raw
    stats["bootstrap_p_holm"] = _holm_adjust(raw)
    stats["wilcoxon_p_holm"] = _holm_adjust(stats.wilcoxon_p.to_numpy())
    stats["significance"] = stats.bootstrap_p_holm.map(significance_label)
    return stats


def wrap_label(label: str, width: int = 34) -> str:
    """Model labels are long snake_case names; break them at underscores."""
    lines, current = [], ""
    for part in label.split("_"):
        piece = f"{current}_{part}" if current else part
        if len(piece) > width and current:
            lines.append(current + "_")
            current = part
        else:
            current = piece
    return "\n".join(lines + [current])


def plot_model(stats: pd.DataFrame, ylim: tuple[float, float], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.9, 5.6))
    fig.subplots_adjust(left=0.17, right=0.97, top=0.70, bottom=0.14)
    for i, condition in enumerate(CONDITIONS):
        for name, _, color in CATEGORIES:
            row = stats[stats.condition.eq(condition) & stats.trial_type.eq(name)].iloc[0]
            x_mouse, x_model = i + X_MOUSE[name], i + X_MODEL[name]
            ax.errorbar(x_mouse, row.mouse_mean, yerr=row.mouse_sem, fmt="o", color=color, ms=7, capsize=4, elinewidth=1.8,
                        capthick=1.8)
            ax.errorbar(x_model, row.model_mean, yerr=row.model_sem, fmt="s", color=color, mfc="white", mew=1.6, ms=6.5, capsize=4,
                        elinewidth=1.8, capthick=1.8)
            top = max(row.mouse_mean + row.mouse_sem, row.model_mean + row.model_sem) + BRACKET_GAP
            ax.plot([x_mouse, x_mouse, x_model, x_model], [top - BRACKET_TIP, top, top, top - BRACKET_TIP], color="black", lw=0.9)
            star = row.significance != "ns"
            ax.text((x_mouse + x_model) / 2, top - (0.003 if star else -0.002), row.significance, ha="center", va="bottom",
                    fontsize=11 if star else 8)
    ax.set_ylim(*ylim)
    ax.set_xlim(-0.55, 2.55)
    ax.set_xticks(range(len(CONDITIONS)), CONDITIONS, fontsize=13)
    for tick, condition in zip(ax.get_xticklabels(), CONDITIONS):
        tick.set_color(CONDITION_COLORS[condition])
    ax.set_ylabel("Performance (mean ± SEM)", fontsize=13)
    ax.tick_params(axis="y", labelsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(False)

    first = stats.iloc[0]
    counts = {name: stats[stats.trial_type.eq(name)].trials.sum() for name, _, _ in CATEGORIES}
    fig.text(0.5, 0.985, wrap_label(first.model_label), ha="center", va="top", fontsize=10.5, fontweight="bold", linespacing=1.15)
    fig.text(0.17, 0.865, f"{len(SUBJECTS)} subjects, {first.sessions} test sessions", fontsize=10, va="top")
    fig.text(0.17, 0.825, f"Short trials (n={counts['Short']:,})", color=CATEGORIES[0][2], fontsize=10, va="top")
    fig.text(0.17, 0.785, f"Long trials (n={counts['Long']:,})", color=CATEGORIES[1][2], fontsize=10, va="top")
    handles = [Line2D([], [], marker="o", ls="none", color="0.25", ms=7, label="Mouse"),
               Line2D([], [], marker="s", ls="none", color="0.25", mfc="white", mew=1.6, ms=6.5, label="Full model")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.975, 0.875), frameon=False, fontsize=10)
    fig.text(0.5, 0.012, "Paired per session, moving-block bootstrap within mouse (L=5);\n"
                         "Holm across 6 comparisons: * p<.05, ** p<.01, *** p<.001",
             ha="center", va="bottom", fontsize=7.5, color="0.3")
    fig.savefig(path)
    plt.close(fig)


def shared_ylim(stats: pd.DataFrame) -> tuple[float, float]:
    low = (stats[["mouse_mean", "model_mean"]].to_numpy() - stats[["mouse_sem", "model_sem"]].to_numpy()).min()
    high = (stats[["mouse_mean", "model_mean"]].to_numpy() + stats[["mouse_sem", "model_sem"]].to_numpy()).max()
    return low - SHARED_YLIM_PAD, high + BRACKET_GAP + 0.035


def main() -> None:
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = dict(zip(MODEL_ORDER, pool.map(compute_stats, MODEL_ORDER)))
    combined = pd.concat(results.values(), ignore_index=True)
    # The mouse is the same mouse in every model's file; anything else means mismatched inputs.
    spread = combined.groupby(["condition", "trial_type"]).mouse_mean.agg(np.ptp).max()
    if spread > 1e-12:
        raise ValueError(f"mouse performance differs across models by {spread}")
    # Axes are shared within each family, so PDFs can be compared by eye; choice-history models need a wider range.
    sensory = combined.model_id.map(has_sensory_term)
    limits = {True: shared_ylim(combined[sensory]), False: shared_ylim(combined[~sensory])}
    for model_id, stats in results.items():
        path = OUT_ROOT / model_id / f"{model_id}_performance_vs_mouse_test_sessions.pdf"
        plot_model(stats, limits[has_sensory_term(model_id)], path)
        print("wrote", path, flush=True)
    combined.to_csv(OUT_ROOT / "performance_vs_mouse_stats_all_models.csv", index=False)


if __name__ == "__main__":
    main()
