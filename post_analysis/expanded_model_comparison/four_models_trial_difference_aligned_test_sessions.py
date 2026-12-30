"""Per-trial difference between mouse choice and model prediction, averaged on the usual alignments.

For every evaluated held-out test trial and each of the four models (sensory, sensory + action history,
sensory + WSLS history, M2 dynamic), with y = mouse choice (1 = long) and p = model P(long):

  signed difference     d = y − p                 (psychometric panels)
                        d = mouse correct − model P(correct)   (transition / rare panels; = ±(y − p))
  absolute difference   |y − p| = 1 − q, where q = model probability of the choice the mouse actually made
  squared difference    (y − p)² (Brier score)
  NLL                   −ln q = −ln(1 − |y − p|)   (Bernoulli cross-entropy; checked per trial against the stored
                                                    per-trial NLL, the run aborts if they differ by > 1e-9)

Each quantity is averaged within the psychometric duration bins (all / short / long blocks) and at each trial
position aligned on block transitions and rare trials, exactly as the behavior figures do (same bins, same
event alignment, same trial selection; ± SEM across the trials/events at each position). Dashed lines mark
each model's mean over all evaluated test trials of the page.

The signed mean measures calibration only (errors of opposite sign cancel). |y − p|, (y − p)² and NLL are all
monotone functions of the same per-trial error, but their AVERAGES can rank models differently: NLL and the
squared difference are proper scoring rules (best expected score only for the true probability), whereas the
absolute difference is not -- its expectation is minimised by pushing predictions toward 0/1, so it rewards
overconfident models (e.g. a sensory model that over-predicts accuracy on rare trials).

Output (in the four_models_superimposed directory, new names):
  four_models_trial_difference_aligned_test_sessions.pdf    pages MC06, MC07, MC08, pooled
  four_models_trial_difference_by_position.csv               page / panel / position / model / metric

Run from the repo root:
  python -m post_analysis.expanded_model_comparison.four_models_trial_difference_aligned_test_sessions
  ... --absolute-pooled   only the pooled page, only the |mouse − model| row (square psychometric / rare panels):
                          four_models_trial_difference_absolute_pooled.pdf (+ .png)
"""
from __future__ import annotations

import argparse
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
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.gridspec import GridSpec

from post_analysis.expanded_model_comparison.action_history_disentangled import RARE_RANGE, TRIAL_RANGE, assign_bins, collect_events, style
from post_analysis.expanded_model_comparison.four_models_superimposed_test_sessions import (
    MODELS,
    OUT_DIR,
    event_row,
    load_subject_all_models,
)
from post_analysis.expanded_model_comparison.full_model_test_sessions import SUBJECTS, n_sessions, valid_trials

METRICS = [  # key, y label, zero line, page-wide dashed line
    ("signed", "mouse − model\n(signed mean)", True, False),
    ("abs", "|mouse − model|\n(absolute mean)", False, True),
    ("sq", "(mouse − model)²\n(squared mean, Brier)", False, True),
    ("nll", "NLL (nats/trial)\n= −ln(1 − |mouse − model|)", False, True),
]

# Page geometry in inches.
PANEL_W = {"psy": 5.6, "trn": 5.6, "rar": 5.6}
SUB_H = {"psy": 2.7, "trn": 2.2, "rar": 2.7}
SUB_GAP = 0.18
H_GAP = {"psy": 1.5, "trn": 1.35, "rar": 1.5}
TOP_SPACE, ROW_HEAD, ROW_FOOT = 2.2, 1.0, 0.9
ALL_KEYS = ["signed", "abs", "sq", "nll"]


def use_absolute_only() -> None:
    """Switch the page to the single |mouse − model| row; psychometric and rare panels square."""
    global METRICS, SUB_H
    METRICS = [m for m in METRICS if m[0] == "abs"]
    SUB_H = {"psy": PANEL_W["psy"], "trn": 3.4, "rar": PANEL_W["rar"]}
FIG_W = 4 * 5.6 + 3 * H_GAP["trn"] + 2.2


def check_identity(df: pd.DataFrame, label: str) -> None:
    ok = df[valid_trials(df)]
    y = ok.choice_long.to_numpy(float)
    for m in MODELS:
        pred = -np.log(1 - np.abs(y - ok[f"p_{m}"].to_numpy(float)))
        err = np.max(np.abs(pred - ok[f"nll_{m}"].to_numpy(float)))
        if not err < 1e-9:
            raise ValueError(f"{label} {m}: stored NLL differs from -ln(1-|y-p|) by {err:.3g}")


def add_metrics_psy(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    y = df.choice_long.to_numpy(float)
    for m in MODELS:
        d = y - df[f"p_{m}"].to_numpy(float)
        df[f"signed_{m}"], df[f"abs_{m}"], df[f"sq_{m}"] = d, np.abs(d), d ** 2
    return df


def add_metrics_events(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows[rows.valid].copy()
    for m in MODELS:
        d = rows["mouse"] - rows[f"correct_{m}"]
        rows[f"signed_{m}"], rows[f"abs_{m}"], rows[f"sq_{m}"] = d, d.abs(), d ** 2
    return rows


def panel_axes(fig, x0, y_top, fig_h, key):
    w, h = PANEL_W[key], SUB_H[key]
    n = len(METRICS)
    gs = GridSpec(n, 1, figure=fig, hspace=SUB_GAP / h, left=x0 / FIG_W, right=(x0 + w) / FIG_W,
                  top=1 - y_top / fig_h, bottom=1 - (y_top + n * h + (n - 1) * SUB_GAP) / fig_h)
    first = fig.add_subplot(gs[0])
    return [first] + [fig.add_subplot(gs[k], sharex=first) for k in range(1, n)]


def row_axes(fig, n, key, y_top, fig_h):
    gap, w = H_GAP[key], PANEL_W[key]
    x0 = (FIG_W - (n * w + (n - 1) * gap)) / 2
    return [panel_axes(fig, x0 + k * (w + gap), y_top, fig_h, key) for k in range(n)]


def draw_panel(axes, x, grouped, overall, title, meta, table, xlabel, points=False):
    for ax, (key, ylabel, zero, dashed) in zip(axes, METRICS):
        for m, (name, color, ls, marker) in MODELS.items():
            mu = grouped[f"{key}_{m}"].mean().reindex(x).to_numpy(float)
            se = grouped[f"{key}_{m}"].sem().reindex(x).to_numpy(float)
            n = grouped.size().reindex(x).fillna(0).to_numpy()
            if points:
                ax.errorbar(xpos(x, grouped), mu, yerr=se, fmt=marker, color=color, ms=3.8, capsize=2, lw=1.0)
                ax.plot(xpos(x, grouped), mu, color=color, ls=ls, lw=1.1)
            else:
                ax.plot(x, mu, color=color, ls=ls, lw=1.4, marker=marker, ms=2.8)
                ax.fill_between(x, mu - se, mu + se, color=color, alpha=.12, lw=0)
            if dashed:
                ax.axhline(overall[key][m], color=color, ls=(0, (4, 3)), lw=.9, alpha=.85)
            for xi, a, b, k in zip(xpos(x, grouped) if points else x, mu, se, n):
                table.append(dict(meta, position=xi, model_id=m, model=name, metric=key, n_trials=int(k), mean=a, sem=b,
                                  page_mean=overall[key][m]))
        if zero:
            ax.axhline(0, color="0.4", lw=.9)
        ax.set_ylabel(ylabel, fontsize=8.5)
        style(ax)
    for ax in axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)
    axes[0].set_title(title, fontsize=11, pad=6)
    axes[-1].set_xlabel(xlabel, fontsize=9.5)


def xpos(x, grouped):
    """Psychometric bins are plotted at their mean stimulus duration; events at their offset."""
    return grouped.duration_s.mean().reindex(x).to_numpy(float) if "duration_s" in grouped.obj else x


def make_page(df, trans, rare, name, table):
    keys = ["psy", "trn", "rar"]
    row_h = [ROW_HEAD + len(METRICS) * SUB_H[k] + (len(METRICS) - 1) * SUB_GAP + ROW_FOOT for k in keys]
    starts = [TOP_SPACE + sum(row_h[:k]) for k in range(3)]
    fig_h = TOP_SPACE + sum(row_h)
    fig = plt.figure(figsize=(FIG_W, fig_h))
    tops = [s + ROW_HEAD for s in starts]
    ok = add_metrics_psy(df[valid_trials(df)])
    overall = {key: {m: ok[f"{key}_{m}"].mean() for m in MODELS} for key in ALL_KEYS}

    def header(k, text):
        fig.text(0.5, 1 - (starts[k] + 0.15) / fig_h, text, ha="center", va="top", fontsize=14, fontweight="bold")

    # psychometric: same trials (warm-up excluded) and the same duration bins as the behavior figures
    d = add_metrics_psy(df[valid_trials(df) & df.warm_up.eq(0)])
    subsets = [("All blocks", d), ("Short block", d[d.true_block.eq("S")]), ("Long block", d[d.true_block.eq("L")])]
    for axes, (title, sub) in zip(row_axes(fig, 3, "psy", tops[0], fig_h), subsets):
        g = sub.assign(_bin=assign_bins(sub)).groupby("_bin")
        x = np.array(sorted(g.groups), dtype=int)
        draw_panel(axes, x, g, overall, f"{title}  (trials={len(sub):,})", dict(page=name, section="psychometric", panel=title),
                   table, "Stimulus duration (s)", points=True)
        for ax in axes:
            ax.axvline(1.25, color="0.6", lw=.8, ls=":")
    header(0, "Psychometric bins  ·  y = mouse choice (1 = long), p = model P(long)")

    def events(axes, rows, offsets, title, section, xlabel, transition):
        r = add_metrics_events(rows)
        g = r.groupby("rel")
        x = np.array(offsets)
        label = f"{title}\nsessions={n_sessions(r)}, events={r.event_id.nunique():,}, trials={len(r):,} aligned"
        draw_panel(axes, x, g, overall, label, dict(page=name, section=section, panel=title), table, xlabel)
        for ax in axes:
            ax.axvline(0, color="black", ls="--", lw=1.0, alpha=.8)
            if transition:
                ax.axvspan(0, offsets[-1] + .5, color="gray", alpha=.08, lw=0)
                ax.set_xlim(offsets[0] - .5, offsets[-1] + .5)

    combos = [("S2L", 0), ("S2L", 1), ("L2S", 0), ("L2S", 1)]
    for axes, (kind, cat) in zip(row_axes(fig, 4, "trn", tops[1], fig_h), combos):
        title = f"{'Short→Long' if kind == 'S2L' else 'Long→Short'} · {'short' if cat == 0 else 'long'} trials"
        events(axes, trans[(trans.kind == kind) & (trans.category == cat)], list(TRIAL_RANGE), title, "block_transition",
               "Trial relative to adjusted block transition", True)
    header(1, "Block transitions  ·  difference = mouse correct − model P(correct)")

    for axes, kind in zip(row_axes(fig, 2, "rar", tops[2], fig_h), ["rare_long", "rare_short"]):
        title = "Rare long trial (in short block)" if kind == "rare_long" else "Rare short trial (in long block)"
        events(axes, rare[rare.kind == kind], list(RARE_RANGE), title, "rare_trial", "Trial relative to rare trial", False)
        axes[-1].set_xticks([-2, -1, 0, 1, 2], ["−2", "−1", "rare", "+1", "+2"])
    header(2, "Rare trials  ·  difference = mouse correct − model P(correct)")

    handles = [plt.Line2D([], [], color=c, ls=ls, marker=mk, lw=1.6, ms=5) for _, c, ls, mk in MODELS.values()]
    labels = [f"{n}   (page mean: signed {overall['signed'][m]:+.4f}, |diff| {overall['abs'][m]:.4f}, "
              f"diff² {overall['sq'][m]:.4f}, NLL {overall['nll'][m]:.4f})"
              for m, (n, *_) in MODELS.items()]
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 1 - 1.15 / fig_h))
    fig.suptitle(f"{name} — per-trial difference between mouse and model, held-out test sessions "
                 f"(sessions={n_sessions(ok)}, evaluated trials={len(ok):,})\n"
                 + ("rows per panel: signed mean (mouse − model)  ·  mean |mouse − model|  ·  mean (mouse − model)²  ·  "
                    "NLL = −ln(1 − |mouse − model|);" if len(METRICS) > 1 else
                    "mean |mouse − model| = mean (1 − model probability of the mouse's actual choice);")
                 + "  dashed = page-wide mean, shading/bars = ± SEM",
                 fontsize=14, fontweight="bold", y=1 - 0.25 / fig_h, va="top")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--absolute-pooled", action="store_true",
                        help="only the pooled page and only the |mouse − model| row")
    absolute_pooled = parser.parse_args().absolute_pooled
    if absolute_pooled:
        use_absolute_only()
    data, trans, rare = {}, {}, {}
    for subject in SUBJECTS:
        data[subject] = load_subject_all_models(subject)
        check_identity(data[subject], subject)
        trans[subject], rare[subject] = collect_events(data[subject], make_row=event_row)
    pages = [(s, data[s], trans[s], rare[s]) for s in SUBJECTS]
    pages.append(("Pooled (MC06 + MC07 + MC08)", pd.concat(data.values(), ignore_index=True),
                  pd.concat(trans.values(), ignore_index=True), pd.concat(rare.values(), ignore_index=True)))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if absolute_pooled:
        name, df, tr, ra = pages[-1]
        fig = make_page(df, tr, ra, name, [])
        pdf_path = OUT_DIR / "four_models_trial_difference_absolute_pooled.pdf"
        fig.savefig(pdf_path)
        fig.savefig(pdf_path.with_suffix(".png"), dpi=110)
        plt.close(fig)
        print("wrote", pdf_path, flush=True)
        return
    pdf_path = OUT_DIR / "four_models_trial_difference_aligned_test_sessions.pdf"
    table: list[dict] = []
    with PdfPages(pdf_path) as pdf:
        for name, df, tr, ra in pages:
            fig = make_page(df, tr, ra, name, table)
            pdf.savefig(fig)
            plt.close(fig)
    pd.DataFrame(table).to_csv(OUT_DIR / "four_models_trial_difference_by_position.csv", index=False)
    print("wrote", pdf_path, flush=True)


if __name__ == "__main__":
    main()
