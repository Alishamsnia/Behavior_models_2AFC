"""Full-model behavior vs mouse on the held-out test sessions, one PDF per expanded-comparison model.

Same panels and event definitions as panel group A of action_history_disentangled.py (psychometrics,
block transitions, rare trials), without any sensory / history disentangling. Pages: MC06, MC07,
MC08, pooled. Every legend states sessions, trials and the model's NLL of the mouse's choices.

NLL is the saved per_trial_negative_log_likelihood, so the all-trials values must reproduce the
comparison tables; main() checks this and refuses to write a model's PDF if they disagree.

Counts in event panels: one trial can sit in several event windows (rare windows overlap heavily),
so "unique" counts distinct trials and "aligned" counts plotted (event, position) points. Event-panel
NLL is taken over the aligned points, i.e. over the same rows the curve averages.

Output: results_post_analysis/expanded_model_comparison/pooled/full_model_test_sessions/<model_id>/

Run from the repo root:  python -m post_analysis.expanded_model_comparison.full_model_test_sessions
"""
from __future__ import annotations

import argparse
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
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.gridspec import GridSpec

from post_analysis.expanded_model_comparison.action_history_disentangled import (
    EPS,
    RARE_RANGE,
    TRIAL_RANGE,
    add_bridge,
    assign_bins,
    bin_stats,
    collect_events,
    fit_data,
    logist,
    style,
)
from post_analysis.expanded_model_comparison.collect import _window_directories
from post_analysis.expanded_model_comparison.config import MODEL_BY_ID, MODEL_ORDER, ExpandedModelSpec

SUBJECTS = ["MC06", "MC07", "MC08"]
ANALYSIS_ROOT = ROOT / "results_post_analysis" / "expanded_model_comparison"
OUT_ROOT = ANALYSIS_ROOT / "pooled" / "full_model_test_sessions"
NLL_COL = "per_trial_negative_log_likelihood"
COLUMNS = ["session_id", "trial_index", "true_block", "category_long", "duration_s", "choice_long", "warm_up",
           "split_role", "model_evaluated", "model_probability_long", NLL_COL]
LEGEND_LINE_PT = 13.5


# ----------------------------------------------------------------------------- data
def result_root(spec: ExpandedModelSpec, subject: str) -> Path:
    """Some runs were written one level deeper (<model>/<mouse>/<model>/<mouse>/...). The standard
    location wins whenever it holds windows; the nested copies that coexist with it are identical."""
    standard = spec.result_root(subject)
    if any(standard.glob("window_*")):
        return standard
    return ROOT / "results_sliding_window" / spec.directory / subject / spec.directory / subject / standard.name


def load_subject(spec: ExpandedModelSpec, subject: str) -> pd.DataFrame:
    frames = []
    for window_id, directory in sorted(_window_directories(result_root(spec, subject)).items()):
        t = pd.read_csv(directory / "trial_predictions.csv", usecols=COLUMNS)
        t = t[t.split_role.eq("test")].copy()
        t["window_id"] = window_id
        frames.append(t)
    if not frames:
        raise FileNotFoundError(f"no windows for {spec.model_id} {subject}")
    df = pd.concat(frames, ignore_index=True)
    df["subject"] = subject
    df["model_evaluated"] = df.model_evaluated.astype(bool)
    df["p_full"] = df.model_probability_long
    return df.sort_values(["window_id", "session_id", "trial_index"]).reset_index(drop=True)


def valid_trials(df: pd.DataFrame) -> pd.Series:
    return df.model_evaluated & df.choice_long.isin([0, 1])


def full_row(r, subject, ev_id, kind, rel, rare=np.nan):
    ok = bool(r.model_evaluated) and r.choice_long in (0, 1)
    row = dict(subject=subject, session_id=r.session_id, trial_index=r.trial_index, event_id=f"{subject}_{ev_id}",
               kind=kind, rel=rel, category=int(r.category_long), valid=ok, rare=rare, bridge=False)
    if ok:
        p = float(np.clip(r.p_full, EPS, 1 - EPS))
        row["mouse"] = float(float(r.choice_long) == r.category_long)
        row["full"] = p if r.category_long == 1 else 1 - p
        row["nll"] = float(r[NLL_COL])
    return row


# ----------------------------------------------------------------------------- legend text
def n_sessions(frame: pd.DataFrame) -> int:
    return frame[["subject", "session_id"]].drop_duplicates().shape[0]


def model_label(nll: pd.Series) -> str:
    return f"Full model  (NLL {nll.mean():.4f}/trial, total {nll.sum():,.1f})"


def set_legend(ax, handles, labels, title: str, fontsize: float = 9.5) -> None:
    """Legend above the axes so the longer count text never covers data; title sits above it."""
    ax.legend(handles, labels, fontsize=fontsize, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0),
              borderaxespad=0.2, handlelength=1.8)
    ax.set_title(title, fontsize=11, pad=6 + LEGEND_LINE_PT * len(labels))


# ----------------------------------------------------------------------------- panels
def psychometric_panel(fig, slot_main, slot_diff, df, title, color, record) -> tuple:
    ax = fig.add_subplot(slot_main)
    axd = fig.add_subplot(slot_diff, sharex=ax)
    df = df.copy()
    df["_bin"] = assign_bins(df)
    y, x, p = (df[c].to_numpy(float) for c in ("choice_long", "duration_s", "p_full"))
    xs = np.linspace(0.15, 2.35, 200)
    nll = df[NLL_COL]
    sessions = n_sessions(df)
    record(title, sessions, np.nan, len(df), len(df), nll)

    m = bin_stats(df.assign(v=y), "v")
    mouse_fit, model_fit = fit_data(x, y), fit_data(x, p)
    b = bin_stats(df.assign(v=p), "v")
    d = bin_stats(df.assign(v=y - p), "v")
    mouse_h = ax.errorbar(m[:, 0], m[:, 1], yerr=m[:, 2], fmt="o", color="black", ms=5, capsize=2.5, lw=1.2, zorder=5)
    ax.errorbar(b[:, 0], b[:, 1], yerr=b[:, 2], fmt="s", color=color, ms=4.5, capsize=2.5, lw=1.1, alpha=.9)
    if np.isfinite(mouse_fit).all():
        ax.plot(xs, logist(xs, *mouse_fit), color="black", lw=1.6)
    if np.isfinite(model_fit).all():
        model_h, = ax.plot(xs, logist(xs, *model_fit), color=color, lw=1.6)
    else:
        model_h, = ax.plot(b[:, 0], b[:, 1], color=color, lw=1.4)
    axd.errorbar(d[:, 0], d[:, 1], yerr=d[:, 2], fmt="o", color=color, ms=4, capsize=2.5, lw=1.1)
    if np.isfinite(mouse_fit).all() and np.isfinite(model_fit).all():
        axd.plot(xs, logist(xs, *mouse_fit) - logist(xs, *model_fit), color=color, lw=1.2)

    ax.axvline(1.25, color="0.6", lw=.8, ls=":")
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("P(choose long)", fontsize=10)
    set_legend(ax, [mouse_h, model_h], [f"Mouse  (sessions={sessions}, trials={len(df):,})", model_label(nll)], title)
    plt.setp(ax.get_xticklabels(), visible=False)
    axd.axhline(0, color="0.5", lw=.8)
    axd.set_ylabel("mouse − model", fontsize=9)
    axd.set_xlabel("Stimulus duration (s)", fontsize=10)
    style(ax)
    style(axd)
    return ax, axd


def event_panel(fig, slot_main, slot_diff, rows, title, offsets, xlabel, color, record, xticks=None, all_rows=None):
    transition = all_rows is not None
    ax = fig.add_subplot(slot_main)
    axd = fig.add_subplot(slot_diff, sharex=ax)
    rows = rows[rows.valid]
    real = rows
    if transition:
        rows = add_bridge(rows)
    full_x = np.array(offsets)
    sessions = n_sessions(real)
    events = real.event_id.nunique()
    unique = real[["subject", "session_id", "trial_index"]].drop_duplicates().shape[0]
    record(title, sessions, events, unique, len(real), real.nll)

    def series(frame, key):
        g = frame.groupby("rel")[key]
        return g.mean().reindex(full_x), g.sem().reindex(full_x)

    def draw(a, mu, se, col, zorder=3):
        shown = mu.notna().to_numpy()
        line, = a.plot(full_x[shown], mu[shown], color=col, lw=1.6, marker="o", ms=2.5, zorder=zorder)
        bm, bs = mu.interpolate(limit_area="inside"), se.interpolate(limit_area="inside")
        a.fill_between(full_x, bm - bs, bm + bs, where=(bm.notna() & bs.notna()).to_numpy(), color=col, alpha=.15, lw=0)
        return line

    mu, se = series(rows, "mouse")
    handles = [draw(ax, mu, se, "black", zorder=5)]
    labels = [f"Mouse  (sessions={sessions}, events={events:,}, trials={unique:,} unique / {len(real):,} aligned)"]
    if transition and rows.bridge.any() and np.isfinite(mu.get(-1, np.nan)):
        handles.append(ax.scatter(-1, mu.loc[-1], s=40, facecolors="white", edgecolors="black", linewidths=1.5, zorder=6))
        labels.append("Previous matching trial")
    handles.append(draw(ax, *series(rows, "full"), color))
    labels.append(model_label(real.nll))
    draw(axd, *series(rows.assign(d=rows["mouse"] - rows["full"]), "d"), color)

    for a in (ax, axd):
        a.axvline(0, color="black", ls="--", lw=1.1, alpha=.8)
        style(a)
        if transition:
            a.axvspan(0, offsets[-1] + .5, color="gray", alpha=.08, lw=0)
            a.set_xlim(offsets[0] - .5, offsets[-1] + .5)
    if transition:
        rr = all_rows.groupby("rel")["rare"]
        rm, rs = rr.mean().reindex(full_x), rr.sem().reindex(full_x)
        tw = ax.twinx()
        rate_h, = tw.plot(full_x, rm, color="gray", lw=1.6, alpha=.85)
        tw.fill_between(full_x, rm - rs, rm + rs, where=(rm.notna() & rs.notna()).to_numpy(), color="gray", alpha=.12, lw=0)
        tw.set_ylim(-0.05, 1.05)
        tw.set_yticks([0, .5, 1], ["0%", "50%", "100%"])
        tw.tick_params(axis="y", colors="gray", labelsize=8)
        tw.spines["top"].set_visible(False)
        tw.spines["right"].set_color("gray")
        handles.append(rate_h)
        labels.append("Rare-trial rate")
    set_legend(ax, handles, labels, title, fontsize=9.0)
    axd.axhline(0, color="0.5", lw=.8)
    plt.setp(ax.get_xticklabels(), visible=False)
    axd.set_xlabel(xlabel, fontsize=9)
    if xticks is not None:
        axd.set_xticks(xticks[0], xticks[1])
    return ax, axd


def row_header(fig, slot, text):
    box = slot.get_position(fig)
    fig.text((box.x0 + box.x1) / 2, box.y1 + 0.056, text, ha="center", va="bottom", fontsize=13, fontweight="bold")


def make_page(spec, df, trans, rare, name, records):
    fig = plt.figure(figsize=(30, 22))
    outer = GridSpec(3, 1, figure=fig, height_ratios=[4.6, 4.2, 3.2], hspace=0.42,
                     left=0.04, right=0.975, top=0.87, bottom=0.04)
    psy, trn, rar = (outer[k].subgridspec(2, 12, height_ratios=[2.9, 1], hspace=0.12, wspace=1.3) for k in range(3))
    color = spec.color

    def recorder(section):
        def record(panel, sessions, events, unique, aligned, nll):
            records.append(dict(model_id=spec.model_id, model_label=spec.label, page=name, section=section, panel=panel,
                                sessions=sessions, events=events, trials_unique=unique, trials_aligned=aligned,
                                nll_mean_per_trial=nll.mean(), nll_total=nll.sum()))
        return record

    d = df[valid_trials(df) & df.warm_up.eq(0)]
    subsets = [("All blocks", d), ("Short block", d[d.true_block.eq("S")]), ("Long block", d[d.true_block.eq("L")])]
    for j, (title, sub) in enumerate(subsets):
        psychometric_panel(fig, psy[0, j * 4:j * 4 + 4], psy[1, j * 4:j * 4 + 4], sub, title, color, recorder("psychometric"))
    row_header(fig, outer[0], "Psychometric curves")

    for j, (kind, cat) in enumerate([("S2L", 0), ("S2L", 1), ("L2S", 0), ("L2S", 1)]):
        rows = trans[(trans.kind == kind) & (trans.category == cat)]
        title = f"{'Short→Long' if kind == 'S2L' else 'Long→Short'} · {'short' if cat == 0 else 'long'} trials"
        ax, _ = event_panel(fig, trn[0, j * 3:j * 3 + 3], trn[1, j * 3:j * 3 + 3], rows, title, list(TRIAL_RANGE),
                            "Trial relative to adjusted block transition", color, recorder("block_transition"),
                            all_rows=trans[trans.kind == kind])
        if j == 0:
            ax.set_ylabel("P(correct)", fontsize=10)
    row_header(fig, outer[1], "Block transitions")

    for j, kind in enumerate(["rare_long", "rare_short"]):
        rows = rare[rare.kind == kind]
        title = "Rare long trial (in short block)" if kind == "rare_long" else "Rare short trial (in long block)"
        ax, _ = event_panel(fig, rar[0, 1 + j * 6:5 + j * 6], rar[1, 1 + j * 6:5 + j * 6], rows, title, list(RARE_RANGE),
                            "Trial relative to rare trial", color, recorder("rare_trial"),
                            xticks=([-2, -1, 0, 1, 2], ["−2", "−1", "rare", "+1", "+2"]))
        if j == 0:
            ax.set_ylabel("P(correct)", fontsize=10)
    row_header(fig, outer[2], "Rare trials")

    ok = df[valid_trials(df)]
    session_mean = ok.groupby(["subject", "session_id"])[NLL_COL].mean().mean()
    fig.suptitle(f"{name} — {spec.label} (full model) vs mouse, held-out test sessions\n"
                 f"sessions={n_sessions(ok)}, evaluated trials={len(ok):,}, "
                 f"NLL {ok[NLL_COL].mean():.4f}/trial (mean of session means {session_mean:.4f}), total {ok[NLL_COL].sum():,.1f}",
                 fontsize=15, fontweight="bold", y=0.985)
    return fig


# ----------------------------------------------------------------------------- run
def check_against_tables(spec, subject, df) -> None:
    """Every subject's evaluated test trials and NLL must reproduce the comparison's pooled_metrics."""
    table = pd.read_csv(ANALYSIS_ROOT / subject / "tables" / "pooled_metrics.csv")
    row = table[table.model_id.eq(spec.model_id) & table.split_role.eq("test")].iloc[0]
    ok = df[valid_trials(df)]
    if len(ok) != row.evaluated_trial_instances or not np.isclose(ok[NLL_COL].mean(), row.pooled_trial_instance_mean_nll, atol=1e-9):
        raise ValueError(f"{spec.model_id} {subject}: {len(ok)} trials, NLL {ok[NLL_COL].mean():.6f} disagree with "
                         f"table {row.evaluated_trial_instances}, {row.pooled_trial_instance_mean_nll:.6f}")


def run_model(model_id: str) -> str:
    spec = MODEL_BY_ID[model_id]
    data, trans, rare = {}, {}, {}
    for subject in SUBJECTS:
        data[subject] = load_subject(spec, subject)
        check_against_tables(spec, subject, data[subject])
        trans[subject], rare[subject] = collect_events(data[subject], make_row=full_row)
    pages = [(s, data[s], trans[s], rare[s]) for s in SUBJECTS]
    pages.append(("Pooled (MC06 + MC07 + MC08)", pd.concat(data.values(), ignore_index=True),
                  pd.concat(trans.values(), ignore_index=True), pd.concat(rare.values(), ignore_index=True)))
    out = OUT_ROOT / model_id
    out.mkdir(parents=True, exist_ok=True)
    pdf_path = out / f"{model_id}_full_model_test_sessions.pdf"
    records: list[dict] = []
    with PdfPages(pdf_path) as pdf:
        for name, df, tr, ra in pages:
            fig = make_page(spec, df, tr, ra, name, records)
            pdf.savefig(fig)
            plt.close(fig)
    pd.DataFrame(records).to_csv(out / f"{model_id}_legend_counts_and_nll.csv", index=False)
    return str(pdf_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=list(MODEL_ORDER), choices=MODEL_ORDER)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for path in pool.map(run_model, args.models):
            print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
