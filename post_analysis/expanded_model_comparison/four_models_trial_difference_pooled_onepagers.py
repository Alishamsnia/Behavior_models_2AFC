"""One-page pooled (MC06 + MC07 + MC08) figures of the per-trial mouse − model difference: psychometric bins and
block transitions only, four models superimposed.

Four PDFs, one page each:
  absolute  (|mouse − model| per trial, then averaged)  ×  held-out test sessions / all sessions
  signed    (mouse − model per trial, then averaged)    ×  held-out test sessions / all sessions

Per trial, y = mouse choice (1 = long), p = model P(long):
  psychometric panels     d = y − p
  block-transition panels d = mouse correct (1/0) − model P(correct)   (= y − p on long trials, −(y − p) on short)
  absolute metric = |d| taken on each trial before averaging; signed metric = d averaged as is.

"Held-out" = the test session of each sliding window (one prediction per trial, as in the other figures).
"All sessions" = every trial instance of every window and split role (train + validation + test). A session used
for training appears in several windows, and train/validation predictions are in-sample; every window's copy is
kept as its own session instance so block alignment never mixes windows. This is the same pooling as the
train/validation rows of pooled_metrics.csv, which every model/mouse/role is checked against (count and mean NLL).

Bins, trial selection (warm-up excluded for psychometrics) and event alignment are those of the behavior figures.
Dashed lines (absolute only) = mean over all evaluated trials of the figure. Bars/shading = ± SEM across trials.

Output: results_post_analysis/expanded_model_comparison/pooled/full_model_test_sessions/four_models_superimposed/
  four_models_absolute_difference_pooled_heldout.pdf / _all_sessions.pdf
  four_models_signed_difference_pooled_heldout.pdf   / _all_sessions.pdf   (+ .png of each)

Run from the repo root:  python -m post_analysis.expanded_model_comparison.four_models_trial_difference_pooled_onepagers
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

import post_analysis.expanded_model_comparison.four_models_trial_difference_aligned_test_sessions as base
from post_analysis.expanded_model_comparison.action_history_disentangled import TRIAL_RANGE, assign_bins, collect_events
from post_analysis.expanded_model_comparison.collect import _window_directories
from post_analysis.expanded_model_comparison.config import MODEL_BY_ID
from post_analysis.expanded_model_comparison.four_models_superimposed_test_sessions import (
    MODELS,
    OUT_DIR,
    TRIAL_KEYS,
    event_row,
    load_subject_all_models,
)
from post_analysis.expanded_model_comparison.full_model_test_sessions import (
    ANALYSIS_ROOT,
    COLUMNS,
    NLL_COL,
    SUBJECTS,
    result_root,
    valid_trials,
)

METRIC_ROWS = {
    "abs": ("abs", "|mouse − model|  (per trial, then averaged)", False, True),
    "signed": ("signed", "mouse − model  (signed, averaged)", True, False),
}
METRIC_TEXT = {
    "abs": "absolute difference |mouse − model|, taken on each trial and then averaged",
    "signed": "signed difference mouse − model, averaged (positive and negative errors cancel)",
}


# ----------------------------------------------------------------------------- data: all split roles
def load_all_roles(subject: str) -> pd.DataFrame:
    """Every trial instance of every window and split role, four models side by side."""
    merged = None
    for model_id in MODELS:
        spec = MODEL_BY_ID[model_id]
        frames = []
        for window_id, directory in sorted(_window_directories(result_root(spec, subject)).items()):
            t = pd.read_csv(directory / "trial_predictions.csv", usecols=COLUMNS)
            t["window_id"] = window_id
            frames.append(t)
        df = pd.concat(frames, ignore_index=True)
        df["subject"] = subject
        df["model_evaluated"] = df.model_evaluated.astype(bool)
        check_roles(spec, subject, df)
        df = df.rename(columns={"model_probability_long": f"p_{model_id}", NLL_COL: f"nll_{model_id}"})
        if merged is None:
            merged = df
        else:
            merged = merged.merge(df[TRIAL_KEYS + [f"p_{model_id}", f"nll_{model_id}"]], on=TRIAL_KEYS, how="left",
                                  validate="one_to_one")
    merged["session_original"] = merged.session_id
    merged["session_id"] = "w" + merged.window_id.astype(str) + ":" + merged.session_id  # one instance per window
    return merged.sort_values(["window_id", "session_id", "trial_index"]).reset_index(drop=True)


def check_roles(spec, subject, df) -> None:
    table = pd.read_csv(ANALYSIS_ROOT / subject / "tables" / "pooled_metrics.csv")
    for role in ("train", "validation", "test"):
        row = table[table.model_id.eq(spec.model_id) & table.split_role.eq(role)].iloc[0]
        ok = df[df.split_role.eq(role) & valid_trials(df)]
        if len(ok) != row.evaluated_trial_instances or not np.isclose(ok[NLL_COL].mean(), row.pooled_trial_instance_mean_nll, atol=1e-9):
            raise ValueError(f"{spec.model_id} {subject} {role}: {len(ok)} trials / NLL {ok[NLL_COL].mean():.6f} disagree with "
                             f"pooled_metrics {row.evaluated_trial_instances} / {row.pooled_trial_instance_mean_nll:.6f}")


# ----------------------------------------------------------------------------- page
def make_page(df, trans, metric: str, scope: str):
    base.METRICS = [METRIC_ROWS[metric]]
    base.SUB_H = {"psy": base.PANEL_W["psy"], "trn": 3.4, "rar": base.PANEL_W["rar"]}
    keys = ["psy", "trn"]
    top_space, row_head, row_foot = 2.5, 1.0, 0.9
    row_h = [row_head + base.SUB_H[k] + row_foot for k in keys]
    starts = [top_space + sum(row_h[:k]) for k in range(2)]
    fig_h = top_space + sum(row_h)
    fig = plt.figure(figsize=(base.FIG_W, fig_h))
    tops = [s + row_head for s in starts]
    ok = base.add_metrics_psy(df[valid_trials(df)])
    overall = {k: {m: ok[f"{k}_{m}"].mean() for m in MODELS} for k in ("signed", "abs")}

    def header(k, text):
        fig.text(0.5, 1 - (starts[k] + 0.15) / fig_h, text, ha="center", va="top", fontsize=14, fontweight="bold")

    d = base.add_metrics_psy(df[valid_trials(df) & df.warm_up.eq(0)])
    subsets = [("All blocks", d), ("Short block", d[d.true_block.eq("S")]), ("Long block", d[d.true_block.eq("L")])]
    for axes, (title, sub) in zip(base.row_axes(fig, 3, "psy", tops[0], fig_h), subsets):
        g = sub.assign(_bin=assign_bins(sub)).groupby("_bin")
        x = np.array(sorted(g.groups), dtype=int)
        base.draw_panel(axes, x, g, overall, f"{title}  (trials={len(sub):,})", {}, [], "Stimulus duration (s)", points=True)
        for ax in axes:
            ax.axvline(1.25, color="0.6", lw=.8, ls=":")
    header(0, "Psychometric bins  ·  y = mouse choice (1 = long), p = model P(long), difference = y − p")

    unit = "session instances" if scope == "all" else "sessions"
    combos = [("S2L", 0), ("S2L", 1), ("L2S", 0), ("L2S", 1)]
    for axes, (kind, cat) in zip(base.row_axes(fig, 4, "trn", tops[1], fig_h), combos):
        r = base.add_metrics_events(trans[(trans.kind == kind) & (trans.category == cat)])
        title = f"{'Short→Long' if kind == 'S2L' else 'Long→Short'} · {'short' if cat == 0 else 'long'} trials"
        n_inst = r[["subject", "session_id"]].drop_duplicates().shape[0]
        label = f"{title}\n{unit}={n_inst}, events={r.event_id.nunique():,}, trials={len(r):,} aligned"
        base.draw_panel(axes, np.array(list(TRIAL_RANGE)), r.groupby("rel"), overall, label, {}, [],
                        "Trial relative to adjusted block transition")
        for ax in axes:
            ax.axvline(0, color="black", ls="--", lw=1.0, alpha=.8)
            ax.axvspan(0, TRIAL_RANGE[-1] + .5, color="gray", alpha=.08, lw=0)
            ax.set_xlim(TRIAL_RANGE[0] - .5, TRIAL_RANGE[-1] + .5)
    header(1, "Block transitions  ·  difference = mouse correct − model P(correct)")

    handles = [plt.Line2D([], [], color=c, ls=ls, marker=mk, lw=1.6, ms=5) for _, c, ls, mk in MODELS.values()]
    labels = [f"{n}   (mean over all trials: {'|diff|' if metric == 'abs' else 'signed diff'} "
              f"{overall[metric][m]:{'.4f' if metric == 'abs' else '+.4f'}}, NLL {ok[f'nll_{m}'].mean():.4f})"
              for m, (n, *_) in MODELS.items()]
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 1 - 1.25 / fig_h))
    n_unique = ok[["subject", "session_original"]].drop_duplicates().shape[0] if scope == "all" else \
        ok[["subject", "session_id"]].drop_duplicates().shape[0]
    if scope == "all":
        roles = ok.split_role.value_counts()
        what = (f"ALL sessions: train + validation + test trial instances of every sliding window "
                f"({n_unique} unique sessions, {ok[['subject', 'session_id']].drop_duplicates().shape[0]} session instances, "
                f"{len(ok):,} trial instances = {roles.get('train', 0):,} train + {roles.get('validation', 0):,} validation + "
                f"{roles.get('test', 0):,} test)")
    else:
        what = f"HELD-OUT test sessions ({n_unique} sessions, {len(ok):,} evaluated trials)"
    fig.suptitle(f"Pooled (MC06 + MC07 + MC08) — {METRIC_TEXT[metric]}\n{what}",
                 fontsize=14, fontweight="bold", y=1 - 0.25 / fig_h, va="top")
    return fig


def main() -> None:
    heldout, allr = {}, {}
    for subject in SUBJECTS:
        heldout[subject] = load_subject_all_models(subject)
        base.check_identity(heldout[subject], subject)
        allr[subject] = load_all_roles(subject)
        base.check_identity(allr[subject], f"{subject} all roles")
    data = {"heldout": heldout, "all": allr}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for scope, frames in data.items():
        trans = pd.concat([collect_events(frames[s], make_row=event_row)[0] for s in SUBJECTS], ignore_index=True)
        df = pd.concat(frames.values(), ignore_index=True)
        for metric in ("abs", "signed"):
            fig = make_page(df, trans, metric, scope)
            name = "absolute" if metric == "abs" else "signed"
            path = OUT_DIR / f"four_models_{name}_difference_pooled_{'heldout' if scope == 'heldout' else 'all_sessions'}.pdf"
            fig.savefig(path)
            fig.savefig(path.with_suffix(".png"), dpi=110)
            plt.close(fig)
            print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
