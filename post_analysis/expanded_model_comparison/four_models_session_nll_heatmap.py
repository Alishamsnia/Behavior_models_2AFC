"""Heatmap of per-session NLL for the four full models on the held-out test sessions.

Rows: test sessions (chronological, one block per mouse). Columns: the four models of
four_models_superimposed_test_sessions.py. Cell: mean per-trial NLL (nats/trial) over that session's
evaluated test trials, the same per-trial NLL as the global comparison. One shared color scale
(lighter = lower NLL = better). The lowest NLL in each row is outlined and bold.

Output (same directory as the four-model figures):
  results_post_analysis/expanded_model_comparison/pooled/full_model_test_sessions/four_models_superimposed/
    four_models_session_nll_heatmap.pdf
    four_models_session_nll.csv

Run from the repo root:  python -m post_analysis.expanded_model_comparison.four_models_session_nll_heatmap
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

from post_analysis.expanded_model_comparison.four_models_superimposed_test_sessions import MODELS, OUT_DIR, load_subject_all_models
from post_analysis.expanded_model_comparison.full_model_test_sessions import SUBJECTS, valid_trials

CMAP = plt.get_cmap("Blues")
MODEL_IDS = list(MODELS)
SHORT = {"m0_sensory": "Sensory", "m1_action_kernel": "Sensory +\naction history",
         "m1_stimulus_kernel": "Sensory +\nWSLS history", "m2_dynamic": "M2 dynamic"}


def session_table() -> pd.DataFrame:
    rows = []
    for subject in SUBJECTS:
        df = load_subject_all_models(subject)
        ok = df[valid_trials(df)]
        for session_id, s in ok.groupby("session_id", sort=False):
            parts = session_id.split("_")
            row = dict(subject=subject, session_id=session_id, date=f"{parts[-2]}_{parts[-1]}", n_trials=len(s))
            row.update({m: s[f"nll_{m}"].mean() for m in MODEL_IDS})
            rows.append(row)
    out = pd.DataFrame(rows).sort_values(["subject", "date"]).reset_index(drop=True)
    out["best_model"] = out[MODEL_IDS].idxmin(axis=1)
    return out


def draw_mouse(ax, t, norm, subject):
    v = t[MODEL_IDS].to_numpy(float)
    ax.imshow(v, cmap=CMAP, norm=norm, aspect="auto", interpolation="nearest")
    best = v.argmin(axis=1)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            dark = norm(v[i, j]) > 0.55
            ax.text(j, i, f"{v[i, j]:.3f}", ha="center", va="center", fontsize=7.5,
                    color="white" if dark else "#1a1a1a", fontweight="bold" if j == best[i] else "normal")
        ax.add_patch(Rectangle((best[i] - .5, i - .5), 1, 1, fill=False, ec="#d62728", lw=1.6))
        ax.text(v.shape[1] - .35, i, f"{t.n_trials.iloc[i]}", ha="left", va="center", fontsize=7, color="0.35")
    ax.set_xticks(range(len(MODEL_IDS)), [SHORT[m] for m in MODEL_IDS], fontsize=8.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(t)), [f"{d[:4]}-{d[4:6]}-{d[6:8]} {d[9:11]}:{d[11:13]}" for d in t.date], fontsize=7.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    wins = t.best_model.value_counts().reindex(MODEL_IDS).fillna(0).astype(int)
    mean_row = "  ".join(f"{t[m].mean():.3f}" for m in MODEL_IDS)
    ax.set_title(f"{subject}  ({len(t)} test sessions)\n"
                 f"sessions won: {' / '.join(str(w) for w in wins)}\nmean of sessions: {mean_row}",
                 fontsize=10, pad=34)
    ax.text(v.shape[1] - .35, -0.9, "trials", ha="left", va="center", fontsize=7, color="0.35")


def main() -> None:
    t = session_table()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT_DIR / "four_models_session_nll.csv", index=False)
    vals = t[MODEL_IDS].to_numpy(float)
    norm = Normalize(vmin=np.floor(vals.min() * 20) / 20, vmax=np.ceil(vals.max() * 20) / 20)
    n_max = t.subject.value_counts().max()
    fig, axes = plt.subplots(1, len(SUBJECTS), figsize=(17, 0.26 * n_max + 3.2),
                             gridspec_kw=dict(wspace=0.55, left=0.07, right=0.93, top=1 - 2.0 / (0.26 * n_max + 3.2), bottom=0.03))
    for ax, subject in zip(axes, SUBJECTS):
        sub = t[t.subject == subject].reset_index(drop=True)
        draw_mouse(ax, sub, norm, subject)
        ax.set_ylim(n_max - .5, -.5)  # same row height in every panel
    cax = fig.add_axes([0.95, 0.25, 0.012, 0.5])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax)
    cb.set_label("Mean NLL per trial (nats) — lower is better", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    wins = t.best_model.value_counts().reindex(MODEL_IDS).fillna(0).astype(int)
    fig.suptitle("Per-session NLL on held-out test sessions — four full models\n"
                 f"all {len(t)} sessions, best model per session (red outline, bold): "
                 + ", ".join(f"{SHORT[m].replace(chr(10), ' ')} {wins[m]}" for m in MODEL_IDS),
                 fontsize=12, fontweight="bold", y=0.995)
    pdf = OUT_DIR / "four_models_session_nll_heatmap.pdf"
    fig.savefig(pdf)
    fig.savefig(pdf.with_suffix(".png"), dpi=150)
    plt.close(fig)
    print("wrote", pdf, flush=True)
    print(t.groupby("subject").best_model.value_counts().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
