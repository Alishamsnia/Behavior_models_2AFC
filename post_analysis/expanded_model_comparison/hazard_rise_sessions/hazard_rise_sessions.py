"""Sessions in which the page-16 model (M2 dynamic block length,
sensory_learnRatio_learnDynamicBlockSwitch_lapse) fits a clearly RISING block-switch hazard,
their average model parameters, and their behaviour.

Hazard (probability scale):  h(r) = sigmoid(ah + bh (r - 23)),  r = trial in block.
Rise over the first 20 trials:  dh = h(20) - h(1).

Threshold (chosen from the data, all 204 windows of 6 mice): dh >= 0.07. A two-group Gaussian mixture on
log10(dh) of the 144 windows with dh > 0 (2 groups beat 1 and 3 by BIC) puts the boundary between a flat
group (typical dh 0.014) and a rising group (typical dh 0.14) at dh = 0.072; only 2 windows lie in
0.06-0.08, and 0.07 is about twice the window-to-window jitter of the flat subjects (90th pct <= 0.034).

A window "passes" if its fit converged and dh >= 0.07.

Page 1 - test sessions: the held-out test session (k + 12) of every passing window k.
Page 2 - training sessions ("adding this session makes h rise"): window k trains sessions k..k+8, so
session s ENTERS at window s-8 and LEAVES after window s. Session s is selected if
  * entry:  dh(s-8) - dh(s-9) > 0       (h rises when s is added),
  * exit:   dh(s+1) - dh(s)   < 0       (h falls when s is removed),
  * the entry window s-8 passes, and the mean dh over the windows containing s is >= 0.07,
  * the four windows s-9, s-8, s, s+1 converged,
  * score = entry - exit is in the top quartile of that subject's scores (all sessions with both an entry
    and an exit window).
Comparison group on both pages: the other sessions (same role) of the subjects that have a selected
session. Opto trials are treated as normal trials (no opto filter anywhere).

Model parameters: a test session takes its window's values; a training session the mean over the windows
that contain it. Behaviour (model-evaluated trials with a valid choice; final, truncated block excluded):
  * accuracy on common / rare trials of biased blocks vs trial in block (7-trial windows centred at
    4, 7, ..., 19, as in the K3 report pages 10 and 13), session-balanced;
  * accuracy on trials 1-10 after a short<->long block switch, split by the length of the block before the
    switch (shorter / longer than the subject's median block length).
Subject-balanced differences (selected - other within a subject, then mean +/- SEM over subjects) are shown
next to the pooled curves because the selected sessions come mostly from MC08.

Outputs: results_post_analysis/expanded_model_comparison/pooled/hazard_rise_sessions/
  hazard_rise_sessions.pdf, selected_test_sessions.csv, selected_training_sessions.csv, window_hazard_rise.csv

  python post_analysis/expanded_model_comparison/hazard_rise_sessions/hazard_rise_sessions.py
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from post_analysis.common import RESULTS_SLIDING_ROOT  # noqa: E402
from post_analysis.expanded_model_comparison.config import WORKFLOW_DIRECTORY  # noqa: E402
from post_analysis.cluster_report_pages import sequence_page as sp  # noqa: E402
from post_analysis.zero_anchored_ward.behavior import adjusted_start  # noqa: E402

MODEL_ID = "m2_dynamic"
MODEL_DIRECTORY = "M2_dynamic_block_length_v1"
MODEL_LABEL = "sensory_learnRatio_learnDynamicBlockSwitch_lapse (page 16)"
PARAMETER_CSV = (REPO / "results_post_analysis" / "expanded_model_comparison" / "pooled" / "parameters"
                 / "model_parameters_6mice_22models_windows.csv")
OUT = REPO / "results_post_analysis" / "expanded_model_comparison" / "pooled" / "hazard_rise_sessions"
MICE = ("MC06", "MC07", "MC08", "YH24LG", "MC16", "MC17")
STYLE = {"MC06": ("#0072B2", "o"), "MC07": ("#D55E00", "s"), "MC08": ("#009E73", "^"),
         "YH24LG": ("#CC79A7", "D"), "MC16": ("#E69F00", "v"), "MC17": ("#56B4E9", "P")}
GROUP_COLOR = {"selected": "#C0392B", "other": "#4D4D4D"}
TRAIN_SESSIONS, TEST_OFFSET = 9, 12  # window k trains k..k+8, tests k+12
DH_THRESHOLD = 0.07
RUN_CENTER, RUN_CAP = 23, 65
RISE_FROM, RISE_TO = 1, 20
TOP_FRACTION = 0.25
WINDOW_CENTRES = (4, 7, 10, 13, 16, 19)
HALF_WIDTH = 3
SWITCH_TRIALS = 10
MIN_SESSIONS_POINT = 3
PARAMETERS = (("w", "w"), ("s0", "s0 (s)"), ("ell_short", "ell_short"), ("ell_long", "ell_long"),
              ("kappa", "kappa"), ("ah", "ah"), ("delta0", "delta0"), ("bh", "bh"), ("dh", "Δh = h(20) − h(1)"),
              ("sigma_0.5", "σ(0.5 s)"), ("sigma_2.0", "σ(2.0 s)"), ("median_duration", "median block (trials)"))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def hazard(ah, bh, r):
    return sigmoid(np.asarray(ah, float)[..., None] + np.asarray(bh, float)[..., None] * (np.asarray(r) - RUN_CENTER))


# ---------------------------------------------------------------- windows and selection
def window_table() -> pd.DataFrame:
    frame = pd.read_csv(PARAMETER_CSV)
    frame = frame[frame["model_id"].eq(MODEL_ID)]
    wide = frame.pivot_table(index=["subject", "window_id"], columns="parameter", values="value").reset_index()
    wide = wide.merge(frame.groupby(["subject", "window_id"])["converged"].first().reset_index(),
                      on=["subject", "window_id"])
    wide["dh"] = sigmoid(wide["ah"] + wide["bh"] * (RISE_TO - RUN_CENTER)) - \
        sigmoid(wide["ah"] + wide["bh"] * (RISE_FROM - RUN_CENTER))
    wide["passes"] = wide["converged"].astype(bool) & wide["dh"].ge(DH_THRESHOLD)
    wide["test_session"] = wide["window_id"] + TEST_OFFSET
    return wide.sort_values(["subject", "window_id"]).reset_index(drop=True)


def select_test(windows: pd.DataFrame) -> pd.DataFrame:
    out = windows[["subject", "window_id", "test_session", "dh", "bh", "ah", "converged", "passes"]].copy()
    out = out.rename(columns={"test_session": "session"})
    out["selected"] = out["passes"]
    return out


def select_training(windows: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mouse, w in windows.groupby("subject"):
        w = w.set_index("window_id")
        n = int(w.index.max())
        for s in range(1, n + TRAIN_SESSIONS):
            containing = [k for k in range(s - TRAIN_SESSIONS + 1, s + 1) if 1 <= k <= n]
            entry_ok = s - TRAIN_SESSIONS >= 1 and s - TRAIN_SESSIONS + 1 <= n
            exit_ok = s + 1 <= n
            row = {"subject": mouse, "session": s, "n_windows": len(containing),
                   "mean_dh": float(w.loc[containing, "dh"].mean()) if containing else np.nan,
                   "entry": np.nan, "exit": np.nan, "score": np.nan, "evaluable": entry_ok and exit_ok}
            if row["evaluable"]:
                k_in, k_before, k_last, k_after = s - TRAIN_SESSIONS + 1, s - TRAIN_SESSIONS, s, s + 1
                row["entry"] = float(w.loc[k_in, "dh"] - w.loc[k_before, "dh"])
                row["exit"] = float(w.loc[k_after, "dh"] - w.loc[k_last, "dh"])
                row["score"] = row["entry"] - row["exit"]
                row["entry_window_passes"] = bool(w.loc[k_in, "passes"])
                row["all_converged"] = bool(w.loc[[k_before, k_in, k_last, k_after], "converged"].astype(bool).all())
            rows.append(row)
    out = pd.DataFrame(rows)
    ev = out["evaluable"]
    cut = out[ev].groupby("subject")["score"].quantile(1 - TOP_FRACTION)
    out["top_quartile"] = ev & out["score"].ge(out["subject"].map(cut))
    out["selected"] = (ev & out["entry"].gt(0) & out["exit"].lt(0) & out["top_quartile"]
                       & out["entry_window_passes"].fillna(False).astype(bool)
                       & out["all_converged"].fillna(False).astype(bool) & out["mean_dh"].ge(DH_THRESHOLD))
    return out


def session_parameters(windows: pd.DataFrame, sessions: pd.DataFrame, role: str) -> pd.DataFrame:
    """One row of model parameters per session: test = its window; training = mean of containing windows."""
    names = [p for p, _ in PARAMETERS]
    rows = []
    for r in sessions.itertuples(index=False):
        w = windows[windows["subject"].eq(r.subject)]
        if role == "test":
            sub = w[w["window_id"].eq(r.window_id)]
        else:
            sub = w[w["window_id"].between(r.session - TRAIN_SESSIONS + 1, r.session)]
        rows.append({"subject": r.subject, "session": r.session, "selected": r.selected,
                     **{n: float(sub[n].mean()) for n in names},
                     "ah_list": sub["ah"].to_numpy(), "bh_list": sub["bh"].to_numpy()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- trials
def load_sessions(mouse: str) -> pd.DataFrame:
    """Every session's trials once (any window that holds it), with chronological rank."""
    root = RESULTS_SLIDING_ROOT / MODEL_DIRECTORY / mouse / WORKFLOW_DIRECTORY
    columns = ["session_id", "chronological_rank", "trial_index", "block_index", "true_block", "true_run_length",
               "trial_type", "block_type", "choice_valid", "model_evaluated", "mouse_correct", "choice_long",
               "source_trial_index", "warm_up"]
    parts, seen = [], set()
    for window in sorted(root.glob("window_*")):
        t = pd.read_csv(window / "trial_predictions.csv", usecols=columns)
        t = t[~t["chronological_rank"].isin(seen)]
        seen.update(t["chronological_rank"].unique())
        parts.append(t)
    trials = pd.concat(parts, ignore_index=True).sort_values(["chronological_rank", "trial_index"])
    # final block of each session is truncated: drop it
    last = trials.groupby("chronological_rank")["block_index"].transform("max")
    trials["final_block"] = trials["block_index"].eq(last)
    block_len = trials.groupby(["chronological_rank", "block_index"])["true_run_length"].transform("max")
    trials["block_length"] = block_len
    trials["subject"] = mouse
    return trials


def common_rare_curves(trials: pd.DataFrame) -> pd.DataFrame:
    """Per session: accuracy on common and rare trials of complete biased blocks, per 7-trial window."""
    t = trials[trials["block_type"].isin(["long_block", "short_block"]) & ~trials["final_block"]
               & trials["model_evaluated"].astype(bool) & trials["choice_valid"].eq(1)]
    common = np.where(t["block_type"].eq("long_block"), "long", "short")
    t = t.assign(kind=np.where(t["trial_type"].eq(common), "common", "rare"))
    rows = []
    for c in WINDOW_CENTRES:
        inside = t[t["true_run_length"].between(c - HALF_WIDTH, c + HALF_WIDTH)]
        g = inside.groupby(["subject", "chronological_rank", "kind"])["mouse_correct"].mean().reset_index()
        rows.append(g.assign(centre=c))
    return pd.concat(rows, ignore_index=True).rename(columns={"chronological_rank": "session"})


def switch_curves(trials: pd.DataFrame) -> pd.DataFrame:
    """Per session: accuracy on trials 1..10 after a short<->long switch, by length of the previous block."""
    blocks = (trials.groupby(["subject", "chronological_rank", "block_index"])
              .agg(block=("true_block", "first"), length=("true_run_length", "max"), final=("final_block", "first"))
              .reset_index().sort_values(["subject", "chronological_rank", "block_index"]))
    blocks["prev_block"] = blocks.groupby(["subject", "chronological_rank"])["block"].shift(1)
    blocks["prev_length"] = blocks.groupby(["subject", "chronological_rank"])["length"].shift(1)
    biased = blocks[blocks["block"].isin(["S", "L"]) & blocks["prev_block"].isin(["S", "L"])
                    & blocks["block"].ne(blocks["prev_block"])].copy()
    median = blocks[blocks["block"].isin(["S", "L"]) & ~blocks["final"]].groupby("subject")["length"].median()
    biased["prev_class"] = np.where(biased["prev_length"] > biased["subject"].map(median), "longer", "shorter")
    t = trials[trials["model_evaluated"].astype(bool) & trials["choice_valid"].eq(1)
               & trials["true_run_length"].le(SWITCH_TRIALS)]
    t = t.merge(biased[["subject", "chronological_rank", "block_index", "prev_class"]],
                on=["subject", "chronological_rank", "block_index"])
    g = t.groupby(["subject", "chronological_rank", "prev_class", "true_run_length"])["mouse_correct"].mean()
    return g.reset_index().rename(columns={"chronological_rank": "session", "true_run_length": "trial"}), median


# ---------------------------------------------------------------- drawing helpers
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=7)


def _mean_sem(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    return values.mean(), (values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.nan)


def group_curve(ax, frame, x, y, group_sessions, label_suffix=""):
    for group in ("selected", "other"):
        d = frame[frame["key"].isin(group_sessions[group])]
        stats = d.groupby(x)[y].agg(["mean", "sem", "count"])
        stats = stats[stats["count"] >= MIN_SESSIONS_POINT]
        ax.errorbar(stats.index, stats["mean"], yerr=stats["sem"], fmt="o-", color=GROUP_COLOR[group], ms=4,
                    capsize=2, lw=1.4, label=f"{group}{label_suffix} (n = {d['key'].nunique()} sessions)")


def balanced_difference(ax, frame, x, y, group_sessions, color="#222222", label=None):
    """selected - other within each subject, then mean +/- SEM over subjects with both groups."""
    diffs = []
    for mouse, d in frame.groupby("subject"):
        a = d[d["key"].isin(group_sessions["selected"])].groupby(x)[y].mean()
        b = d[d["key"].isin(group_sessions["other"])].groupby(x)[y].mean()
        if len(a) and len(b):
            diffs.append((a - b).rename(mouse))
    if not diffs:
        ax.text(0.5, 0.5, "no subject with both groups", transform=ax.transAxes, ha="center", fontsize=8)
        return 0
    m = pd.concat(diffs, axis=1)
    mean, sem = m.mean(axis=1), m.sem(axis=1)
    ax.errorbar(m.index, mean, yerr=sem, fmt="o-", color=color, ms=4, capsize=2, lw=1.4, label=label)
    for mouse in m.columns:
        ax.plot(m.index, m[mouse], color=STYLE[mouse][0], lw=0.7, alpha=0.6, marker=STYLE[mouse][1], ms=2.5)
    ax.axhline(0, color="0.6", lw=0.8, ls="--")
    return m.shape[1]


# ---------------------------------------------------------------- page
def page(role: str, windows: pd.DataFrame, selection: pd.DataFrame, trials: pd.DataFrame,
         curves: pd.DataFrame, switches: pd.DataFrame, medians: pd.Series) -> plt.Figure:
    subjects = sorted(selection.loc[selection["selected"], "subject"].unique(), key=MICE.index)
    pool = selection[selection["subject"].isin(subjects)]
    if role == "training":
        pool = pool[pool["n_windows"] > 0]
    sel_keys = set(zip(pool.loc[pool["selected"], "subject"], pool.loc[pool["selected"], "session"]))
    oth_keys = set(zip(pool.loc[~pool["selected"], "subject"], pool.loc[~pool["selected"], "session"]))
    groups = {"selected": sel_keys, "other": oth_keys}
    for frame in (curves, switches):
        frame["key"] = list(zip(frame["subject"], frame["session"]))
    params = session_parameters(windows, pool, role)
    n_sessions = {"selected": len(sel_keys), "other": len(oth_keys)}

    fig = plt.figure(figsize=(18, 27), layout="constrained")
    head, sel_fig, par_fig, beh_fig, foot = fig.subfigures(5, 1, height_ratios=(0.9, 4.2, 6.6, 9.0, 2.4))
    title = ("Page 1 — TEST sessions: held-out session of every window with a clearly rising hazard"
             if role == "test" else
             "Page 2 — TRAINING sessions: adding the session to the 9-session fit makes the hazard rise")
    head.text(0.01, 0.75, title, fontsize=14, fontweight="bold", va="center")
    head.text(0.01, 0.3, f"Model: {MODEL_LABEL}.  h(r) = sigmoid(ah + bh·(r − 23));  Δh = h(20) − h(1);  "
              f"a window passes if converged and Δh ≥ {DH_THRESHOLD}.  Opto trials treated as normal trials.",
              fontsize=9, color="0.3", va="center")

    # --- selection: dh chronology per subject + table
    grid = sel_fig.add_gridspec(2, len(MICE), height_ratios=(1, 0.55))
    for i, mouse in enumerate(MICE):
        ax = sel_fig.add_subplot(grid[0, i])
        w = windows[windows["subject"].eq(mouse)]
        color, marker = STYLE[mouse]
        ax.plot(w["window_id"], w["dh"], color=color, lw=1)
        ax.scatter(w["window_id"], w["dh"], c=np.where(w["passes"], color, "white"), edgecolors=color, s=18,
                   marker=marker, zorder=3, linewidths=0.8)
        ax.axhline(DH_THRESHOLD, color="0.4", ls="--", lw=0.8)
        s = selection[(selection["subject"] == mouse) & selection["selected"]]
        if role == "test":
            marks = s["window_id"]
            ax.set_xlabel("window k", fontsize=7)
        else:
            marks = s["session"] - TRAIN_SESSIONS + 1  # entry window
            ax.set_xlabel("window k", fontsize=7)
        ax.scatter(list(marks), np.full(len(marks), -0.012), marker="|", s=60, color=GROUP_COLOR["selected"],
                   clip_on=False, zorder=4)
        ax.set_title(f"{mouse}: {int(s.shape[0])} selected", fontsize=9, color=color, loc="left")
        ax.set_ylim(-0.02, max(0.2, float(windows["dh"].max()) * 1.05) if mouse in ("MC08", "YH24LG") else 0.2)
        if i == 0:
            ax.set_ylabel("Δh = h(20) − h(1)", fontsize=8)
        _style(ax)
    note = ("filled = window passes (converged, Δh ≥ 0.07); red ticks = " +
            ("windows whose test session (k + 12) is selected" if role == "test"
             else "entry window (k = s − 8) of a selected session; window k trains sessions k … k+8"))
    ax = sel_fig.add_subplot(grid[1, :])
    ax.axis("off")
    lines = []
    for mouse in MICE:
        s = selection[(selection["subject"] == mouse) & selection["selected"]]
        if role == "test":
            items = [f"{int(r.session)} (Δh {r.dh:.2f})" for r in s.itertuples()]
        else:
            items = [f"{int(r.session)} (in {r.entry:+.2f}, out {r.exit:+.2f})" for r in s.itertuples()]
        lines += textwrap.wrap(f"{mouse}:  " + (", ".join(items) if items else "none"), 175,
                               subsequent_indent=" " * 8)
    ax.text(0, 1.0, note, fontsize=7.5, color="0.35", va="top").set_in_layout(False)
    ax.text(0, 0.86, "Selected sessions (chronological session number" +
            (", Δh of its window)" if role == "test" else ", Δh change when it enters / leaves the fit)"),
            fontsize=9, fontweight="bold", va="top").set_in_layout(False)
    ax.text(0, 0.72, "\n".join(lines), fontsize=7.5, va="top", family="monospace",
            linespacing=1.45).set_in_layout(False)

    # --- model parameters: hazard curve + parameter grid
    grid = par_fig.add_gridspec(3, 6, width_ratios=(2.2, 1, 1, 1, 1, 1))
    r = np.arange(1, RUN_CAP + 1)
    hz_curves = {}
    for group, flag in (("selected", True), ("other", False)):
        p = params[params["selected"].eq(flag)]
        if not len(p):
            continue
        curves_h = np.vstack([hazard(a, b, r).mean(axis=0) for a, b in zip(p["ah_list"], p["bh_list"])])
        hz_curves[group] = (curves_h.mean(axis=0), curves_h.std(axis=0, ddof=1) / np.sqrt(len(curves_h)), len(p))
    for k, (xmax, ttl) in enumerate(((RUN_CAP, "Mean hazard curve (± SEM over sessions); grey = r 1–20"),
                                    (RISE_TO, f"Zoom: r {RISE_FROM}–{RISE_TO} (own y scale)"))):
        ax = par_fig.add_subplot(grid[0:2, 0] if k == 0 else grid[2, 0])
        keep = r <= xmax
        lo, hi = [], []
        for group, (m, s, n) in hz_curves.items():
            ax.fill_between(r[keep], (m - s)[keep], (m + s)[keep], color=GROUP_COLOR[group], alpha=0.15, lw=0)
            ax.plot(r[keep], m[keep], color=GROUP_COLOR[group], lw=2, marker="o" if k else None, ms=2.5,
                    label=f"{group} (n = {n})")
            lo.append(((m - s)[keep]).min()); hi.append(((m + s)[keep]).max())
        if k == 0:
            ax.axvspan(RISE_FROM, RISE_TO, color="0.92", zorder=0)
            ax.set_xlim(0, RUN_CAP)
            ax.legend(fontsize=7.5, frameon=False)
        else:
            pad = 0.05 * (max(hi) - min(lo))
            ax.set_ylim(min(lo) - pad, max(hi) + pad)
            ax.set_xlim(RISE_FROM - 0.5, RISE_TO + 0.5)
            ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlabel("run length r (trial in block)", fontsize=8)
        ax.set_ylabel("hazard h(r)", fontsize=8)
        ax.set_title(ttl, fontsize=9, loc="left")
        _style(ax)
    for i, (name, label) in enumerate(PARAMETERS):
        ax = par_fig.add_subplot(grid[i // 5, 1 + i % 5])
        for j, (group, flag) in enumerate((("selected", True), ("other", False))):
            p = params[params["selected"].eq(flag)]
            m, s = _mean_sem(p[name])
            ax.errorbar(j, m, yerr=s, fmt="o", color=GROUP_COLOR[group], ms=6, capsize=3, lw=1.4)
            for mouse, q in p.groupby("subject"):
                ax.scatter(j + 0.22, q[name].mean(), color=STYLE[mouse][0], marker=STYLE[mouse][1], s=16, zorder=3)
        ax.set_xticks([0, 1], ["selected", "other"], fontsize=7)
        ax.set_xlim(-0.5, 1.6)
        ax.set_title(label, fontsize=8.5, loc="left")
        _style(ax)
    par_fig.suptitle("Average page-16 model parameters (big marker = mean ± SEM over sessions; small = subject means)"
                     + ("" if role == "test" else "; a training session = mean over the windows containing it"),
                     fontsize=10, x=0.01, ha="left", fontweight="bold")

    # --- behaviour
    grid = beh_fig.add_gridspec(3, 3)
    for row, kind in enumerate(("common", "rare")):
        d = curves[curves["kind"].eq(kind)]
        ax = beh_fig.add_subplot(grid[row, 0])
        group_curve(ax, d, "centre", "mouse_correct", groups)
        ax.set_title(f"Accuracy on {kind.upper()} trials vs trial in block (pooled sessions)", fontsize=9, loc="left")
        ax.set_ylabel("P(correct)", fontsize=8)
        ax.set_xticks(WINDOW_CENTRES)
        ax.legend(fontsize=7, frameon=False)
        _style(ax)
        ax = beh_fig.add_subplot(grid[row, 1])
        n = balanced_difference(ax, d, "centre", "mouse_correct", groups)
        ax.set_title(f"{kind.upper()}: selected − other, within subject ({n} subjects)", fontsize=9, loc="left")
        ax.set_ylabel("Δ P(correct)", fontsize=8)
        ax.set_xticks(WINDOW_CENTRES)
        _style(ax)
    ax = beh_fig.add_subplot(grid[0:2, 2])
    common = curves[curves["kind"].eq("common")].set_index(["subject", "session", "centre"])["mouse_correct"]
    rare = curves[curves["kind"].eq("rare")].set_index(["subject", "session", "centre"])["mouse_correct"]
    gap = (common - rare).dropna().reset_index(name="gap")
    gap["key"] = list(zip(gap["subject"], gap["session"]))
    group_curve(ax, gap, "centre", "gap", groups)
    ax.set_title("Common − rare accuracy (block-prior use) vs trial in block", fontsize=9, loc="left")
    ax.set_ylabel("P(correct | common) − P(correct | rare)", fontsize=8)
    ax.set_xlabel("7-trial window centre (trial in block)", fontsize=8)
    ax.set_xticks(WINDOW_CENTRES)
    ax.legend(fontsize=7, frameon=False)
    _style(ax)
    for col, group in enumerate(("selected", "other")):
        ax = beh_fig.add_subplot(grid[2, col])
        d = switches[switches["key"].isin(groups[group])]
        for cls, ls in (("shorter", ":"), ("longer", "-")):
            stats = d[d["prev_class"].eq(cls)].groupby("trial")["mouse_correct"].agg(["mean", "sem", "count"])
            stats = stats[stats["count"] >= MIN_SESSIONS_POINT]
            ax.errorbar(stats.index, stats["mean"], yerr=stats["sem"], fmt="o", ls=ls, color=GROUP_COLOR[group],
                        mfc=GROUP_COLOR[group] if cls == "longer" else "white", ms=4, capsize=2, lw=1.3,
                        label=f"previous block {cls} than median")
        ax.set_title(f"{group.upper()}: accuracy after a short↔long switch", fontsize=9, loc="left")
        ax.set_xlabel("trial in the new block", fontsize=8)
        ax.set_ylabel("P(correct)", fontsize=8)
        ax.legend(fontsize=7, frameon=False)
        _style(ax)
    ax = beh_fig.add_subplot(grid[2, 2])
    rows = []
    for group in ("selected", "other"):
        d = switches[switches["key"].isin(groups[group])]
        w = d.pivot_table(index=["subject", "session", "trial"], columns="prev_class", values="mouse_correct")
        if {"longer", "shorter"} <= set(w.columns):
            diff = (w["longer"] - w["shorter"]).dropna().groupby("trial").agg(["mean", "sem", "count"])
            diff = diff[diff["count"] >= MIN_SESSIONS_POINT]
            ax.errorbar(diff.index, diff["mean"], yerr=diff["sem"], fmt="o-", color=GROUP_COLOR[group], ms=4,
                        capsize=2, lw=1.3, label=group)
    ax.axhline(0, color="0.6", lw=0.8, ls="--")
    ax.set_title("After a longer − after a shorter previous block", fontsize=9, loc="left")
    ax.set_xlabel("trial in the new block", fontsize=8)
    ax.set_ylabel("Δ P(correct)", fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    _style(ax)
    beh_fig.suptitle("Behaviour of the " + ("held-out test sessions" if role == "test" else "selected training sessions")
                     + " (opto = normal trials; final truncated block excluded)", fontsize=10, x=0.01, ha="left",
                     fontweight="bold")

    # --- footnote
    ax = foot.add_subplot(1, 1, 1)
    ax.axis("off")
    rule = ("Selection: a window passes if its fit converged and Δh = h(20) − h(1) ≥ 0.07; the test session (k + 12) "
            "of every passing window is selected." if role == "test" else
            "Selection: window k trains sessions k…k+8, so session s enters at window s−8 and leaves after window s. "
            "Selected if Δh rises when it enters (Δh(s−8) − Δh(s−9) > 0), falls when it leaves (Δh(s+1) − Δh(s) < 0), "
            "the entry window passes, mean Δh of the windows containing s ≥ 0.07, windows s−9, s−8, s, s+1 converged, "
            "and score = entry − exit is in the subject's top quartile.")
    text = [
        rule,
        "Threshold 0.07 from the data: a 2-group Gaussian mixture on log10 Δh (windows with Δh > 0; best by BIC) separates "
        "a flat group (≈ 0.014) from a rising group (≈ 0.14) at Δh = 0.072; only 2 of 204 windows lie in 0.06–0.08.",
        "'Other' = the remaining " + ("test" if role == "test" else "training") + " sessions of the subjects that have a "
        "selected session. Selected sessions come mostly from MC08, so the within-subject differences (middle column) "
        "are the fair comparison.",
        f"Accuracy curves: complete biased blocks; 7-trial windows centred at {', '.join(map(str, WINDOW_CENTRES))} "
        "(as K3 report pages 10 and 13); per-session means, then mean ± SEM over sessions; points need ≥ 3 sessions.",
        "Switch curves: short↔long switches; 'longer / shorter' = the block before the switch is longer / not longer than "
        "the subject's median biased-block length (" + ", ".join(f"{m} {medians[m]:.0f}" for m in medians.index
                                                              if m in subjects) + " trials).",
        "Prediction of a rising hazard: the block prior weakens later in the block (rare accuracy up, common − rare gap "
        "down with trial in block) and adaptation after a switch is faster when the previous block was longer.",
    ]
    fig.groups, fig.n_sessions = groups, n_sessions
    wrapped = [textwrap.fill(line, 230) for line in text]
    ax.text(0, 1, "\n".join(wrapped), fontsize=8, va="top", color="0.25", linespacing=1.6).set_in_layout(False)
    return fig


# ---------------------------------------------------------------- sequences (K3 report pages 10 and 13)
GROUP_LABEL = {1: "selected", 2: "other"}


def tagged_trials(trials: pd.DataFrame, groups: dict) -> pd.DataFrame:
    """Trial table in the form sequence_page.collect expects; cluster_label 1 = selected, 2 = other.
    Every trial of the session is kept (no opto filter); choices without a valid response have correct = NaN."""
    key = list(zip(trials["subject"], trials["chronological_rank"]))
    label = np.select([pd.Series(key).isin(groups["selected"]).to_numpy(),
                       pd.Series(key).isin(groups["other"]).to_numpy()], [1, 2], 0)
    t = trials.assign(cluster_label=label)
    t = t[t["cluster_label"] > 0].copy()
    common = np.where(t["true_block"].eq("L"), "long", "short")
    t["is_rare"] = t["true_block"].isin(["S", "L"]) & t["trial_type"].ne(common)
    t["correct"] = np.where(t["choice_valid"].eq(1), t["mouse_correct"], np.nan).astype(float)
    return t


def pair_events(tagged: pd.DataFrame) -> pd.DataFrame:
    """Page 13: two consecutive trials (common -> [rare], rare -> [common]) inside one 7-trial window of a complete
    adjusted biased block (same block / window rules as page 10); the second trial is scored."""
    rows = []
    for key, full in tagged.groupby(sp.KEYS, sort=False):
        g = full[full.warm_up.eq(0) & full.true_block.isin(["S", "L"])].sort_values("source_trial_index")
        g = g.reset_index(drop=True)
        if not len(g):
            continue
        block, rare, correct = g.true_block.to_numpy(), g.is_rare.to_numpy(bool), g.correct.to_numpy(float)
        switches = np.flatnonzero(block[1:] != block[:-1]) + 1
        starts = [0] + [adjusted_start(rare, block, int(i)) for i in switches]
        label = int(g.cluster_label.iloc[0])
        for lo, hi in zip(starts[:-1], starts[1:]):
            for target in range(lo + 1, hi):
                if not np.isfinite(correct[target - 1:target + 1]).all() or rare[target - 1] == rare[target]:
                    continue
                kind = "common_to_rare" if rare[target] else "rare_to_common"
                for start in range(0, hi - lo - 6, 3):
                    centre = start + 4
                    if target - 1 - lo >= start and target - lo < start + 7:
                        rows.append(dict(subject=key[0], session_id=key[1], cluster_label=label, kind=kind,
                                         window_center=centre, performance=correct[target]))
    return pd.DataFrame(rows)


def _group_panel(ax, frame, title, ylabel, zero=False, mean="mean", sem="sem", n="n", min_n=sp.MIN_EVENTS):
    for label, name in GROUP_LABEL.items():
        d = frame[frame["cluster_label"].eq(label) & frame[n].ge(min_n) & frame["window_center"].le(sp.MAX_CENTER)]
        d = d.sort_values("window_center")
        ax.errorbar(d["window_center"], d[mean], yerr=d[sem], fmt="o-", color=GROUP_COLOR[name], ms=4, capsize=2,
                    lw=1.4, label=name)
    if zero:
        ax.axhline(0, color="0.6", lw=0.8, ls="--")
    ax.set_xticks(sp.CENTERS)
    ax.set_title(title, fontsize=8.5, loc="left")
    ax.set_ylabel(ylabel, fontsize=7.5)
    ax.set_xlabel("7-trial window centre (trial in block)", fontsize=7.5)
    _style(ax)


def sequence_page(role: str, trials: pd.DataFrame, groups: dict, n_sessions: dict) -> plt.Figure:
    tagged = tagged_trials(trials, groups)
    tagged = tagged.assign(session_id=tagged["session_id"].astype(str))
    events = sp.collect(tagged)
    s = sp.summary(events)
    diffs = sp.differences(events, s)
    pairs = pair_events(tagged)
    pair_stats = (pairs.groupby(["cluster_label", "kind", "window_center"])["performance"]
                  .agg(mean="mean", sem="sem", n="size").reset_index())

    fig = plt.figure(figsize=(18, 19), layout="constrained")
    head, *row_figs, pair_fig, foot = fig.subfigures(6, 1, height_ratios=(0.7, 3.2, 3.2, 3.2, 3.2, 1.3))
    head.text(0.01, 0.7, ("Page 1b — TEST sessions" if role == "test" else "Page 2b — TRAINING sessions")
              + ": sequence dynamics (K3 report pages 10 and 13), selected vs other", fontsize=14,
              fontweight="bold", va="center")
    head.text(0.01, 0.25, f"selected n = {n_sessions['selected']} sessions, other n = {n_sessions['other']} sessions "
              "(same subjects).  C = common stimulus, R = rare stimulus, [ ] = the trial whose correctness is plotted.",
              fontsize=9, color="0.3", va="center")
    for row_fig, (row_title, panels) in zip(row_figs, sp.ROWS):
        axes = row_fig.subplots(1, 4)
        for ax, (panel, trace, title, ylabel, zero) in zip(axes, panels):
            if trace in ("punished_minus_rewarded", "post_minus_pre"):
                d = diffs[diffs["panel"].eq(panel) & diffs["metric"].eq(trace)]
            else:
                d = s[s["panel"].eq(panel) & s["trace"].eq(trace)]
            _group_panel(ax, d, title, ylabel, zero)
        for ax in axes[len(panels):]:
            ax.axis("off")
        axes[0].legend(fontsize=7.5, frameon=False)
        row_fig.suptitle(row_title, fontsize=10.5, x=0.01, ha="left", fontweight="bold")
    axes = pair_fig.subplots(1, 4)
    for ax, (kind, title, ylabel) in zip(axes, (
            ("common_to_rare", "Common → [rare]", "Accuracy on the rare trial"),
            ("rare_to_common", "Rare → [common]", "Accuracy on the common trial"))):
        _group_panel(ax, pair_stats[pair_stats["kind"].eq(kind)], title, ylabel)
    for ax in axes[2:]:
        ax.axis("off")
    axes[0].legend(fontsize=7.5, frameon=False)
    pair_fig.suptitle("Adjacent common and rare trials (page 13)", fontsize=10.5, x=0.01, ha="left", fontweight="bold")
    ax = foot.add_subplot(1, 1, 1)
    ax.axis("off")
    ax.text(0, 1, "\n".join(textwrap.fill(line, 230) for line in (
        "Events built by the K3 report's own code (post_analysis/cluster_report_pages/sequence_page.collect) for rows 1–3: "
        "non-warm-up trials of complete adjusted biased blocks (block start moved back over rare trials before a formal "
        "switch; final block excluded); 7-trial windows, step 3, centre = start + 4; the whole sequence lies inside the window.",
        "Page-13 pairs rebuilt with the same block and window rules: two consecutive trials of different type; the second is "
        "scored. Pooled event mean ± event SEM over all sessions of a group (as in the K3 report); points need ≥ 5 events; "
        "differences: SE combines both traces, post − pre is paired within each sequence.",
        "Opto trials are treated as normal trials here (the K3 report page 13 excluded them). Overlapping windows are "
        "dependent. Selected sessions come mostly from MC08.")),
        fontsize=8, va="top", color="0.25", linespacing=1.6).set_in_layout(False)
    return fig


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    windows = window_table()
    test = select_test(windows)
    training = select_training(windows)
    windows.to_csv(OUT / "window_hazard_rise.csv", index=False)
    test.to_csv(OUT / "selected_test_sessions.csv", index=False)
    training.to_csv(OUT / "selected_training_sessions.csv", index=False)
    trials = pd.concat([load_sessions(m) for m in MICE], ignore_index=True)
    curves = common_rare_curves(trials)
    switches, medians = switch_curves(trials)
    with PdfPages(OUT / "hazard_rise_sessions.pdf") as pdf:
        for role, selection in (("test", test), ("training", training)):
            fig = page(role, windows, selection, trials, curves.copy(), switches.copy(), medians)
            pdf.savefig(fig)
            plt.close(fig)
            fig = sequence_page(role, trials, fig.groups, fig.n_sessions)
            pdf.savefig(fig)
            plt.close(fig)
    for role, s in (("test", test), ("training", training)):
        print(role, s[s["selected"]].groupby("subject").size().to_dict())
    print(OUT / "hazard_rise_sessions.pdf")


if __name__ == "__main__":
    main()
