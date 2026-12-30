"""Mouse behavior with four full models superimposed, on the held-out test sessions.

Same panels, trial selection and NLL as full_model_test_sessions.py, one PDF with pages MC06, MC07,
MC08 and pooled. Models: sensory, sensory + action history, sensory + WSLS history, M2 dynamic.

Output: results_post_analysis/expanded_model_comparison/pooled/full_model_test_sessions/four_models_superimposed/

Run from the repo root:  python -m post_analysis.expanded_model_comparison.four_models_superimposed_test_sessions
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
from post_analysis.expanded_model_comparison.config import MODEL_BY_ID
from post_analysis.expanded_model_comparison.full_model_test_sessions import (
    NLL_COL,
    OUT_ROOT,
    SUBJECTS,
    check_against_tables,
    load_subject,
    n_sessions,
    set_legend,
    valid_trials,
)

# model_id: (legend name, color, linestyle, marker). Color follows the registry family where it can;
# linestyle and marker keep the models apart without relying on color.
MODELS = {
    "m0_sensory": ("Sensory", "#228833", "--", "^"),
    "m1_action_kernel": ("Sensory + action history", "#4477AA", "-", "s"),
    "m1_stimulus_kernel": ("Sensory + WSLS history", "#AA3377", "-.", "D"),
    "m2_dynamic": ("M2 dynamic", "#EE6677", ":", "v"),
}
TRIAL_KEYS = ["window_id", "session_id", "trial_index"]
OUT_DIR = OUT_ROOT / "four_models_superimposed"


def load_subject_all_models(subject: str) -> pd.DataFrame:
    """One row per test trial, with each model's P(long) and per-trial NLL side by side."""
    merged = None
    for model_id in MODELS:
        spec = MODEL_BY_ID[model_id]
        df = load_subject(spec, subject)
        check_against_tables(spec, subject, df)
        if not np.isfinite(df.loc[valid_trials(df), ["p_full", NLL_COL]].to_numpy()).all():
            raise ValueError(f"{model_id} {subject}: nonfinite prediction on an evaluated trial")
        renamed = df.rename(columns={"p_full": f"p_{model_id}", NLL_COL: f"nll_{model_id}"}).drop(columns="model_probability_long")
        if merged is None:
            merged = renamed
        else:
            merged = merged.merge(renamed[TRIAL_KEYS + [f"p_{model_id}", f"nll_{model_id}"]], on=TRIAL_KEYS, how="left", validate="one_to_one")
    return merged


def event_row(r, subject, ev_id, kind, rel, rare=np.nan):
    ok = bool(r.model_evaluated) and r.choice_long in (0, 1)
    row = dict(subject=subject, session_id=r.session_id, trial_index=r.trial_index, event_id=f"{subject}_{ev_id}",
               kind=kind, rel=rel, category=int(r.category_long), valid=ok, rare=rare, bridge=False)
    if ok:
        row["mouse"] = float(float(r.choice_long) == r.category_long)
        for model_id in MODELS:
            p = float(np.clip(r[f"p_{model_id}"], EPS, 1 - EPS))
            row[f"correct_{model_id}"] = p if r.category_long == 1 else 1 - p
            row[f"nll_{model_id}"] = float(r[f"nll_{model_id}"])
    return row


def model_legend(name: str, nll: pd.Series) -> str:
    return f"{name}  (NLL {nll.mean():.4f}/trial, total {nll.sum():,.1f})"


def psychometric_panel(fig, slot_main, slot_diff, df, title, record):
    ax = fig.add_subplot(slot_main)
    axd = fig.add_subplot(slot_diff, sharex=ax)
    df = df.copy()
    df["_bin"] = assign_bins(df)
    y, x = df.choice_long.to_numpy(float), df.duration_s.to_numpy(float)
    xs = np.linspace(0.15, 2.35, 200)
    sessions = n_sessions(df)
    m = bin_stats(df.assign(v=y), "v")
    mouse_fit = fit_data(x, y)
    mouse_h = ax.errorbar(m[:, 0], m[:, 1], yerr=m[:, 2], fmt="o", color="black", ms=5.5, capsize=2.5, lw=1.3, zorder=6)
    if np.isfinite(mouse_fit).all():
        ax.plot(xs, logist(xs, *mouse_fit), color="black", lw=2.0, zorder=5)
    handles, labels = [mouse_h], [f"Mouse  (sessions={sessions}, trials={len(df):,})"]
    for model_id, (name, color, ls, marker) in MODELS.items():
        p = df[f"p_{model_id}"].to_numpy(float)
        nll = df[f"nll_{model_id}"]
        record(model_id, title, sessions, np.nan, len(df), len(df), nll)
        b = bin_stats(df.assign(v=p), "v")
        d = bin_stats(df.assign(v=y - p), "v")
        fit = fit_data(x, p)
        ax.errorbar(b[:, 0], b[:, 1], yerr=b[:, 2], fmt=marker, color=color, ms=4, capsize=2, lw=1.0, alpha=.9)
        if np.isfinite(fit).all():
            line, = ax.plot(xs, logist(xs, *fit), color=color, lw=1.7, ls=ls)
        else:
            line, = ax.plot(b[:, 0], b[:, 1], color=color, lw=1.5, ls=ls)
        axd.errorbar(d[:, 0], d[:, 1], yerr=d[:, 2], fmt=marker, color=color, ms=3.5, capsize=2, lw=1.0)
        if np.isfinite(mouse_fit).all() and np.isfinite(fit).all():
            axd.plot(xs, logist(xs, *mouse_fit) - logist(xs, *fit), color=color, lw=1.3, ls=ls)
        handles.append(line)
        labels.append(model_legend(name, nll))
    ax.axvline(1.25, color="0.6", lw=.8, ls=":")
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("P(choose long)", fontsize=10)
    set_legend(ax, handles, labels, title)
    plt.setp(ax.get_xticklabels(), visible=False)
    axd.axhline(0, color="0.5", lw=.8)
    axd.set_ylabel("mouse − model", fontsize=9)
    axd.set_xlabel("Stimulus duration (s)", fontsize=10)
    style(ax)
    style(axd)


def event_panel(fig, slot_main, slot_diff, rows, title, offsets, xlabel, record, xticks=None, all_rows=None):
    transition = all_rows is not None
    ax = fig.add_subplot(slot_main)
    axd = fig.add_subplot(slot_diff, sharex=ax)
    real = rows[rows.valid]
    rows = add_bridge(real) if transition else real
    full_x = np.array(offsets)
    sessions = n_sessions(real)
    events = real.event_id.nunique()
    unique = real[["subject", "session_id", "trial_index"]].drop_duplicates().shape[0]

    def series(frame, key):
        g = frame.groupby("rel")[key]
        return g.mean().reindex(full_x), g.sem().reindex(full_x)

    def draw(a, mu, se, color, ls="-", marker="o", lw=1.5, zorder=3, alpha=.10):
        shown = mu.notna().to_numpy()
        line, = a.plot(full_x[shown], mu[shown], color=color, ls=ls, lw=lw, marker=marker, ms=2.8, zorder=zorder)
        bm, bs = mu.interpolate(limit_area="inside"), se.interpolate(limit_area="inside")
        a.fill_between(full_x, bm - bs, bm + bs, where=(bm.notna() & bs.notna()).to_numpy(), color=color, alpha=alpha, lw=0)
        return line

    mu, se = series(rows, "mouse")
    handles = [draw(ax, mu, se, "black", lw=2.0, zorder=6, alpha=.18)]
    labels = [f"Mouse  (sessions={sessions}, events={events:,}, trials={unique:,} unique / {len(real):,} aligned)"]
    if transition and rows.bridge.any() and np.isfinite(mu.get(-1, np.nan)):
        handles.append(ax.scatter(-1, mu.loc[-1], s=40, facecolors="white", edgecolors="black", linewidths=1.5, zorder=7))
        labels.append("Previous matching trial")
    for model_id, (name, color, ls, marker) in MODELS.items():
        nll = real[f"nll_{model_id}"]
        record(model_id, title, sessions, events, unique, len(real), nll)
        handles.append(draw(ax, *series(rows, f"correct_{model_id}"), color, ls, marker))
        labels.append(model_legend(name, nll))
        draw(axd, *series(rows.assign(d=rows["mouse"] - rows[f"correct_{model_id}"]), "d"), color, ls, marker)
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
        rate_h, = tw.plot(full_x, rm, color="gray", lw=1.4, alpha=.8)
        tw.fill_between(full_x, rm - rs, rm + rs, where=(rm.notna() & rs.notna()).to_numpy(), color="gray", alpha=.10, lw=0)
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
    return ax


def row_header(fig, slot, text):
    box = slot.get_position(fig)
    fig.text((box.x0 + box.x1) / 2, box.y1 + 0.068, text, ha="center", va="bottom", fontsize=13, fontweight="bold")


def make_page(df, trans, rare, name, records):
    fig = plt.figure(figsize=(30, 25))
    outer = GridSpec(3, 1, figure=fig, height_ratios=[4.6, 4.2, 3.2], hspace=0.50, left=0.04, right=0.975, top=0.865, bottom=0.035)
    psy, trn, rar = (outer[k].subgridspec(2, 12, height_ratios=[2.9, 1], hspace=0.12, wspace=1.3) for k in range(3))

    def recorder(section):
        def record(model_id, panel, sessions, events, unique, aligned, nll):
            records.append(dict(model_id=model_id, page=name, section=section, panel=panel, sessions=sessions, events=events,
                                trials_unique=unique, trials_aligned=aligned, nll_mean_per_trial=nll.mean(), nll_total=nll.sum()))
        return record

    d = df[valid_trials(df) & df.warm_up.eq(0)]
    subsets = [("All blocks", d), ("Short block", d[d.true_block.eq("S")]), ("Long block", d[d.true_block.eq("L")])]
    for j, (title, sub) in enumerate(subsets):
        psychometric_panel(fig, psy[0, j * 4:j * 4 + 4], psy[1, j * 4:j * 4 + 4], sub, title, recorder("psychometric"))
    row_header(fig, outer[0], "Psychometric curves")

    for j, (kind, cat) in enumerate([("S2L", 0), ("S2L", 1), ("L2S", 0), ("L2S", 1)]):
        rows = trans[(trans.kind == kind) & (trans.category == cat)]
        title = f"{'Short→Long' if kind == 'S2L' else 'Long→Short'} · {'short' if cat == 0 else 'long'} trials"
        ax = event_panel(fig, trn[0, j * 3:j * 3 + 3], trn[1, j * 3:j * 3 + 3], rows, title, list(TRIAL_RANGE),
                         "Trial relative to adjusted block transition", recorder("block_transition"), all_rows=trans[trans.kind == kind])
        if j == 0:
            ax.set_ylabel("P(correct)", fontsize=10)
    row_header(fig, outer[1], "Block transitions")

    for j, kind in enumerate(["rare_long", "rare_short"]):
        rows = rare[rare.kind == kind]
        title = "Rare long trial (in short block)" if kind == "rare_long" else "Rare short trial (in long block)"
        ax = event_panel(fig, rar[0, 1 + j * 6:5 + j * 6], rar[1, 1 + j * 6:5 + j * 6], rows, title, list(RARE_RANGE),
                         "Trial relative to rare trial", recorder("rare_trial"), xticks=([-2, -1, 0, 1, 2], ["−2", "−1", "rare", "+1", "+2"]))
        if j == 0:
            ax.set_ylabel("P(correct)", fontsize=10)
    row_header(fig, outer[2], "Rare trials")

    ok = df[valid_trials(df)]
    fig.suptitle(f"{name} — mouse vs four full models, held-out test sessions\n"
                 f"sessions={n_sessions(ok)}, evaluated trials={len(ok):,}",
                 fontsize=15, fontweight="bold", y=0.985)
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
    pdf_path = OUT_DIR / "four_models_superimposed_test_sessions.pdf"
    records: list[dict] = []
    with PdfPages(pdf_path) as pdf:
        for name, df, tr, ra in pages:
            fig = make_page(df, tr, ra, name, records)
            pdf.savefig(fig)
            plt.close(fig)
    pd.DataFrame(records).to_csv(OUT_DIR / "four_models_legend_counts_and_nll.csv", index=False)
    print("wrote", pdf_path, flush=True)


if __name__ == "__main__":
    main()
