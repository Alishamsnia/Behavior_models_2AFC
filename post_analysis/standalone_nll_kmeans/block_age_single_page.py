"""Single-page, enlarged version of the cross-cluster sequence page for all
biased blocks (page 12 of the K5 block-age/sequence report).

Same numbers as the report page: read from the report's own tables
(sequence_pooled_window_summary.csv, sequence_cross_cluster_derived.csv),
same >= MIN_EVENTS support rule, same error bars. Presentation changes only:
larger panels and text, no grid, shared cluster colours, and the window-centre
axis shown up to 19.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .block_age_report import COLORS, MARKERS, MIN_EVENTS, INK, MUTED

MAX_CENTRE = 19
CENTRES = [4, 7, 10, 13, 16, 19]
SPEC = [("E", "rewarded_common", "E | after rewarded common", "P(correct)"),
        ("E", "punished_common", "E | after punished common", "P(correct)"),
        (None, "E_gap", "E | punished - rewarded", "Difference in P(correct)"),
        None,
        ("F", "pre", "F | common before rare", "P(correct)"),
        ("F", "rare", "F | rare trial", "P(correct)"),
        ("F", "post", "F | common after rare", "P(correct)"),
        (None, "F_post_minus_pre", "F | post - pre (paired)", "Difference in P(correct)")]


def _panel(ax, frame, k, zero):
    lo, hi = [], []
    for c in range(1, k + 1):
        e = frame[frame.cluster.eq(c) & frame.n.ge(MIN_EVENTS) & frame.window_center.le(MAX_CENTRE)].sort_values("window_center")
        if e.empty:
            continue
        sem = e["sem"].fillna(0)
        ax.errorbar(e.window_center, e["mean"], yerr=sem, color=COLORS[c], marker=MARKERS[c], ms=8, lw=2.2,
                    capsize=3.5, elinewidth=1.5, mew=0, label=f"C{c}")
        lo.append((e["mean"] - sem).min()); hi.append((e["mean"] + sem).max())
    if lo:
        low, high = min(lo), max(hi)
        if zero:
            low, high = min(low, 0), max(high, 0)
        pad = max((high - low) * .10, .01)
        ax.set_ylim(low - pad, high + pad)
    if zero:
        ax.axhline(0, color=MUTED, lw=1.1, ls="--")
    ax.set_xlim(2.5, MAX_CENTRE + 1.5)
    ax.set_xticks(CENTRES)
    ax.grid(False)
    ax.tick_params(labelsize=13, colors=INK, width=1.1, length=5)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(1.1); ax.spines[side].set_color(INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("7-trial window centre (trial in block)", fontsize=13, color=INK)


def make(folder, k=5, context="All"):
    folder = Path(folder)
    s = pd.read_csv(folder / "tables/sequence_pooled_window_summary.csv")
    der = pd.read_csv(folder / "tables/sequence_cross_cluster_derived.csv")
    fig, axes = plt.subplots(2, 4, figsize=(24, 13))
    fig.subplots_adjust(left=.055, right=.985, top=.86, bottom=.1, hspace=.42, wspace=.32)
    for ax, sp in zip(axes.ravel(), SPEC):
        if sp is None:
            ax.axis("off"); continue
        kind, key, title, ylabel = sp
        if kind is None:
            frame = der[der.context.eq(context) & der.metric.eq(key)]
        else:
            frame = s[s.context.eq(context) & s.panel.eq(kind) & s.trace.eq(key)]
        _panel(ax, frame, k, zero=kind is None)
        ax.set_title(title, fontsize=16, weight="bold", color=INK, pad=12)
        ax.set_ylabel(ylabel, fontsize=13, color=INK)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[0, 3].legend(handles, labels, loc="center left", fontsize=15, title="Cluster", title_fontsize=15,
                      frameon=False, markerscale=1.3, handlelength=2.4)
    fig.text(.055, .955, f"Cross-cluster sequence dynamics: all biased blocks (K={k})", fontsize=24, weight="bold", color=INK)
    fig.text(.055, .912, "One line per standalone-NLL share K-means cluster. E: correctness after a rewarded vs punished common trial; "
             "F: common trial before a rare, the rare trial, and the common trial after it.", fontsize=13, color=MUTED)
    fig.text(.055, .025, f"Pooled event mean +/- SEM; gap SE combines both traces' SEM; post - pre is paired within each sequence. "
             f"Windows with < {MIN_EVENTS} events are not drawn. Window centres 4-{MAX_CENTRE} shown. Y range per panel; dashed line = no difference.",
             fontsize=11, color=MUTED)
    out = folder / f"K{k}_cross_cluster_sequences_all_biased_blocks_single_page.pdf"
    plt.rcParams.update({"pdf.fonttype": 42})
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out
