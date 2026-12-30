"""Four-model superimposed figure with each model's per-trial NLL aligned under the averaged behavior.

Top of every panel: exactly the probability-averaged behavior of four_models_superimposed_test_sessions.py
(mouse vs each model's mean P(long) / P(correct)). Bottom of every panel, in place of the mouse − model
strip: each model's mean per-trial NLL (nats/trial, the same per-trial NLL as the global model comparison)
at each duration bin / aligned trial position, ± SEM across the trials (events) at that position. Dashed
horizontal lines mark each model's mean NLL over all evaluated test trials on that page, so the aligned
values sit on the same scale as the overall comparison. Lower is better.

Psychometric and rare-trial main axes are square; block-transition main axes are elongated.

Output (same directory as the probability version, different names):
  results_post_analysis/expanded_model_comparison/pooled/full_model_test_sessions/four_models_superimposed/
    four_models_superimposed_nll_aligned_test_sessions.pdf
    four_models_nll_aligned_by_position.csv      one row per page / panel / position / model

Run from the repo root:  python -m post_analysis.expanded_model_comparison.four_models_superimposed_nll_aligned_test_sessions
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
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.gridspec import GridSpec

from post_analysis.expanded_model_comparison.action_history_disentangled import RARE_RANGE, TRIAL_RANGE, assign_bins, collect_events, style
from post_analysis.expanded_model_comparison.four_models_superimposed_test_sessions import (
    MODELS,
    OUT_DIR,
    event_panel,
    event_row,
    load_subject_all_models,
    psychometric_panel,
)
from post_analysis.expanded_model_comparison.full_model_test_sessions import LEGEND_LINE_PT, SUBJECTS, n_sessions, valid_trials

# Page geometry in inches.
# The NLL axes are the same size as the P(correct) / P(long) axes above them.
PANEL, GAP = 5.6, 0.35
MAIN_H = {"psy": PANEL, "trn": 3.4, "rar": PANEL}
H_GAP = {"psy": 1.3, "trn": 1.25, "rar": 1.3}
TOP_SPACE, ROW_HEAD, ROW_FOOT = 1.3, 2.25, 0.85
FIG_W = 4 * PANEL + 3 * H_GAP["trn"] + 1.6


def panel_slot(fig, x0_in, y_top_in, fig_h, main_h):
    gs = GridSpec(2, 1, figure=fig, height_ratios=[main_h, main_h], hspace=GAP / main_h,
                  left=x0_in / FIG_W, right=(x0_in + PANEL) / FIG_W,
                  top=1 - y_top_in / fig_h, bottom=1 - (y_top_in + 2 * main_h + GAP) / fig_h)
    return gs[0], gs[1]


def row_slots(fig, n, key, y_top_in, fig_h):
    gap = H_GAP[key]
    x0 = (FIG_W - (n * PANEL + (n - 1) * gap)) / 2
    return [panel_slot(fig, x0 + k * (PANEL + gap), y_top_in, fig_h, MAIN_H[key]) for k in range(n)]


def drawn(fig, draw_fn):
    """Run one of the original panel functions and return (main axes, its lower axes)."""
    n0 = len(fig.axes)
    draw_fn()
    new = fig.axes[n0:]
    return new[0], new[1]


def nll_axes(axd, x, stats, overall, xlabel, table, meta, line=True):
    """Replace the mouse − model strip by per-position mean NLL ± SEM; dashed line = page-wide mean NLL."""
    axd.cla()
    for model_id, (name, color, ls, marker) in MODELS.items():
        mu, se, n = stats[model_id]
        if line:
            axd.plot(x, mu, color=color, ls=ls, lw=1.4, marker=marker, ms=3)
            axd.fill_between(x, mu - se, mu + se, color=color, alpha=.12, lw=0)
        else:
            axd.errorbar(x, mu, yerr=se, fmt=marker, color=color, ms=4, capsize=2, lw=1.0, ls=ls)
            axd.plot(x, mu, color=color, ls=ls, lw=1.0)
        axd.axhline(overall[model_id], color=color, ls=(0, (4, 3)), lw=.9, alpha=.8)
        for xi, m, s, k in zip(x, mu, se, n):
            table.append(dict(meta, position=xi, model_id=model_id, model=name, n_trials=int(k),
                              nll_mean=m, nll_sem=s, nll_overall_page=overall[model_id]))
    axd.set_ylabel("NLL (nats/trial)", fontsize=9)
    axd.set_xlabel(xlabel, fontsize=9 if line else 10)
    style(axd)


def make_page(df, trans, rare, name, records, table):
    keys = ["psy", "trn", "rar"]
    row_h = [ROW_HEAD + 2 * MAIN_H[k] + GAP + ROW_FOOT for k in keys]
    starts = [TOP_SPACE + sum(row_h[:k]) for k in range(3)]
    fig_h = TOP_SPACE + sum(row_h)
    fig = plt.figure(figsize=(FIG_W, fig_h))
    tops = [s + ROW_HEAD for s in starts]
    ok = df[valid_trials(df)]
    overall = {m: ok[f"nll_{m}"].mean() for m in MODELS}

    def header(k, text):
        fig.text(0.5, 1 - (starts[k] + 0.25) / fig_h, text, ha="center", va="top", fontsize=14, fontweight="bold")

    def recorder(section):
        def record(model_id, panel, sessions, events, unique, aligned, nll):
            records.append(dict(model_id=model_id, page=name, section=section, panel=panel, sessions=sessions, events=events,
                                trials_unique=unique, trials_aligned=aligned, nll_mean_per_trial=nll.mean(), nll_total=nll.sum()))
        return record

    # psychometric: NLL per duration bin (same bins as the behavior points)
    d = df[valid_trials(df) & df.warm_up.eq(0)]
    subsets = [("All blocks", d), ("Short block", d[d.true_block.eq("S")]), ("Long block", d[d.true_block.eq("L")])]
    for (main, low), (title, sub) in zip(row_slots(fig, 3, "psy", tops[0], fig_h), subsets):
        ax, axd = drawn(fig, lambda: psychometric_panel(fig, main, low, sub, title, recorder("psychometric")))
        ax.set_title(title, fontsize=11, pad=14 + LEGEND_LINE_PT * (1 + len(MODELS)))
        g = sub.assign(_bin=assign_bins(sub)).groupby("_bin")
        x = g.duration_s.mean().to_numpy()
        order = np.argsort(x)
        stats = {m: (g[f"nll_{m}"].mean().to_numpy()[order], g[f"nll_{m}"].sem().to_numpy()[order],
                     g.size().to_numpy()[order]) for m in MODELS}
        nll_axes(axd, x[order], stats, overall, "Stimulus duration (s)", table,
                 dict(page=name, section="psychometric", panel=title), line=False)
        axd.axvline(1.25, color="0.6", lw=.8, ls=":")
    header(0, "Psychometric curves  ·  lower: per-trial NLL by duration bin (dashed = page-wide mean NLL)")

    def event_nll(axd, rows, offsets, xlabel, transition, meta):
        real = rows[rows.valid]
        x = np.array(offsets)
        g = real.groupby("rel")
        stats = {m: (g[f"nll_{m}"].mean().reindex(x).to_numpy(), g[f"nll_{m}"].sem().reindex(x).to_numpy(),
                     g.size().reindex(x).fillna(0).to_numpy()) for m in MODELS}
        nll_axes(axd, x, stats, overall, xlabel, table, meta)
        axd.axvline(0, color="black", ls="--", lw=1.1, alpha=.8)
        if transition:
            axd.axvspan(0, offsets[-1] + .5, color="gray", alpha=.08, lw=0)
            axd.set_xlim(offsets[0] - .5, offsets[-1] + .5)

    combos = [("S2L", 0), ("S2L", 1), ("L2S", 0), ("L2S", 1)]
    for j, ((main, low), (kind, cat)) in enumerate(zip(row_slots(fig, 4, "trn", tops[1], fig_h), combos)):
        rows = trans[(trans.kind == kind) & (trans.category == cat)]
        title = f"{'Short→Long' if kind == 'S2L' else 'Long→Short'} · {'short' if cat == 0 else 'long'} trials"
        xlabel = "Trial relative to adjusted block transition"
        ax, axd = drawn(fig, lambda: event_panel(fig, main, low, rows, title, list(TRIAL_RANGE), xlabel,
                                                 recorder("block_transition"), all_rows=trans[trans.kind == kind]))
        event_nll(axd, rows, list(TRIAL_RANGE), xlabel, True, dict(page=name, section="block_transition", panel=title))
        if j == 0:
            ax.set_ylabel("P(correct)", fontsize=10)
    header(1, "Block transitions  ·  lower: per-trial NLL at each aligned trial (dashed = page-wide mean NLL)")

    for j, ((main, low), kind) in enumerate(zip(row_slots(fig, 2, "rar", tops[2], fig_h), ["rare_long", "rare_short"])):
        rows = rare[rare.kind == kind]
        title = "Rare long trial (in short block)" if kind == "rare_long" else "Rare short trial (in long block)"
        xlabel = "Trial relative to rare trial"
        ax, axd = drawn(fig, lambda: event_panel(fig, main, low, rows, title, list(RARE_RANGE), xlabel, recorder("rare_trial")))
        event_nll(axd, rows, list(RARE_RANGE), xlabel, False, dict(page=name, section="rare_trial", panel=title))
        axd.set_xticks([-2, -1, 0, 1, 2], ["−2", "−1", "rare", "+1", "+2"])
        if j == 0:
            ax.set_ylabel("P(correct)", fontsize=10)
    header(2, "Rare trials  ·  lower: per-trial NLL at each aligned trial (dashed = page-wide mean NLL)")

    nll_txt = ", ".join(f"{MODELS[m][0]} {overall[m]:.4f}" for m in MODELS)
    fig.suptitle(f"{name} — mouse vs four full models, held-out test sessions: averaged behavior and aligned per-trial NLL\n"
                 f"sessions={n_sessions(ok)}, evaluated trials={len(ok):,}; page-wide NLL/trial: {nll_txt}",
                 fontsize=15, fontweight="bold", y=1 - 0.3 / fig_h, va="top")
    return fig


def main() -> None:
    data, trans, rare = {}, {}, {}
    for subject in SUBJECTS:
        data[subject] = load_subject_all_models(subject)
        trans[subject], rare[subject] = collect_events(data[subject], make_row=event_row)
    pages = [(s, data[s], trans[s], rare[s]) for s in SUBJECTS]
    pages.append(("Pooled (MC06 + MC07 + MC08)", pd.concat(data.values(), ignore_index=True),
                  pd.concat(trans.values(), ignore_index=True), pd.concat(rare.values(), ignore_index=True)))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / "four_models_superimposed_nll_aligned_test_sessions.pdf"
    records: list[dict] = []
    table: list[dict] = []
    with PdfPages(pdf_path) as pdf:
        for name, df, tr, ra in pages:
            fig = make_page(df, tr, ra, name, records, table)
            pdf.savefig(fig)
            plt.close(fig)
    pd.DataFrame(table).to_csv(OUT_DIR / "four_models_nll_aligned_by_position.csv", index=False)
    print("wrote", pdf_path, flush=True)


if __name__ == "__main__":
    main()
