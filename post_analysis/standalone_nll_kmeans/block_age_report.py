"""Single-PDF report for one standalone-NLL share K-means partition (K=3, 4 or 5): block age
for all clusters and pooled sequence dynamics with a cross-cluster comparison."""
from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from .block_age import PHASES, LAST, SCAN_W, MIN_COMPLETE_LENGTH
from .plots import COLORS as CLUSTER_PALETTE

# Same cluster colours as every other figure of this run (plots.COLORS, C1 first).
COLORS = {c: CLUSTER_PALETTE[c - 1] for c in range(1, 6)}
MARKERS = {1: "o", 2: "s", 3: "D", 4: "^", 5: "v"}
NAMES = {c: f"C{c}" for c in range(1, 6)}
K = 5  # set by make_report
CONTEXTS = ["All", "Short", "Long"]
SEQ_CONTEXT = {"All": "All biased blocks", "Short": "Short block", "Long": "Long block"}
CTX_SHORT = {"All": "All biased blocks", "Short": "Short blocks", "Long": "Long blocks"}
CTX_LABEL = {"All": "All biased blocks", "Short": "Short blocks (short stimulus common)", "Long": "Long blocks (long stimulus common)"}
TRACES = {"E": [("rewarded_common", "After rewarded common", "#1c5cab"), ("punished_common", "After punished common", "#d55926")],
          "F": [("pre", "Common before rare", "#1c5cab"), ("rare", "Rare", "#d55926"), ("post", "Common after rare", "#199e70")]}
MIN_EVENTS = 5
INK, MUTED = "#1a1a19", "#6b6a63"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold",
                     "axes.titlesize": 10, "legend.frameon": False, "legend.fontsize": 7.5, "grid.color": "#e4e3de", "grid.linewidth": .6})


def page(title, subtitle, rows, cols, size=(16, 10.5)):
    fig, axes = plt.subplots(rows, cols, figsize=size, squeeze=False)
    fig.subplots_adjust(left=.07, right=.97, top=.84, bottom=.1, hspace=.55, wspace=.28)
    fig.text(.07, .955, title, fontsize=17, weight="bold", color=INK)
    fig.text(.07, .9, "\n".join(textwrap.wrap(subtitle, 190)), fontsize=9.5, color=MUTED, va="center")
    return fig, axes


def foot(fig, text):
    fig.text(.07, .025, "\n".join(textwrap.wrap(text, 210)), fontsize=8, color=MUTED, va="bottom")


def pp(x):
    return f"{100 * x:+.1f}" if np.isfinite(x) else "n/a"


# ---------------------------------------------------------------- sequences
def load_sequences(root, seq):
    labels = pd.read_csv(root / "selected_session_clusters.csv").query(f"K == {K}").reset_index(drop=True)
    used = pd.read_csv(seq / "session_clusters_used.csv")
    pd.testing.assert_frame_equal(used[labels.columns].reset_index(drop=True), labels)
    ev = {"E": pd.read_csv(seq / "common_outcome_window_events.csv"), "F": pd.read_csv(seq / "rare_sequence_window_events.csv")}
    lab = labels.set_index("session_id").cluster_label
    for e in ev.values():
        if not e.session_id.map(lab).eq(e.cluster_label).all():
            raise ValueError("Sequence event cluster labels disagree with frozen K-means labels")
    return ev


def seq_summary(ev, seq):
    rows = []
    for kind, f in ev.items():
        for ctx in CONTEXTS:
            g = f if ctx == "All" else f[f.block_context.eq(SEQ_CONTEXT[ctx])]
            for (c, w, tr), e in g.groupby(["cluster_label", "window_center", "trace"]):
                rows.append(dict(panel=kind, context=ctx, cluster=c, window_center=w, trace=tr, mean=e.performance.mean(), sem=e.performance.sem(), n=len(e)))
    s = pd.DataFrame(rows, columns=["panel","context","cluster","window_center","trace","mean","sem","n"])
    # Consistency with the published pooled window summary.
    ref = pd.read_csv(seq / "window_summary.csv").query("subject == 'All subjects pooled'")
    ref = ref.assign(context=ref.block_context.map({v: k for k, v in SEQ_CONTEXT.items()}))
    m = s.merge(ref, left_on=["panel", "context", "cluster", "window_center", "trace"], right_on=["panel", "context", "cluster_label", "window_center", "trace"], suffixes=("", "_ref"))
    if len(m) != len(s) or len(m) != len(ref) or not np.allclose(m["mean"].to_numpy(float), m["mean_ref"].to_numpy(float)) or not (m.n == m.n_sequences).all():
        raise ValueError("Pooled sequence summary does not reproduce window_summary.csv")
    return s


def derived(ev, s):
    """E gap (punished - rewarded) and paired F post - pre per window."""
    rows = []
    e = s[s.panel.eq("E")].pivot_table(index=["context", "cluster", "window_center"], columns="trace", values=["mean", "sem", "n"])
    for idx, r in e.iterrows():
        if r.get(("n", "punished_common"), 0) >= MIN_EVENTS and r.get(("n", "rewarded_common"), 0) >= MIN_EVENTS:
            rows.append(dict(metric="E_gap", context=idx[0], cluster=idx[1], window_center=idx[2],
                             mean=r[("mean", "punished_common")] - r[("mean", "rewarded_common")],
                             sem=np.hypot(r[("sem", "punished_common")], r[("sem", "rewarded_common")]), n=r[("n", "punished_common")]))
    f = ev["F"]
    for ctx in CONTEXTS:
        g = f if ctx == "All" else f[f.block_context.eq(SEQ_CONTEXT[ctx])]
        p = g.pivot_table(index=["cluster_label", "window_center", "sequence_id"], columns="trace", values="performance").reset_index()
        p = p.reindex(columns=["cluster_label", "window_center", "sequence_id", "pre", "post"])
        p["d"] = p["post"] - p["pre"]
        for (c, w), h in p.groupby(["cluster_label", "window_center"]):
            if len(h) >= MIN_EVENTS:
                rows.append(dict(metric="F_post_minus_pre", context=ctx, cluster=c, window_center=w, mean=h.d.mean(), sem=h.d.sem(), n=len(h)))
    return pd.DataFrame(rows, columns=["metric","context","cluster","window_center","mean","sem","n"])


def session_metrics(ev):
    """Block-collapsed, one value per session: unique sequences only."""
    out = []
    for ctx in CONTEXTS:
        E = ev["E"] if ctx == "All" else ev["E"][ev["E"].block_context.eq(SEQ_CONTEXT[ctx])]
        F = ev["F"] if ctx == "All" else ev["F"][ev["F"].block_context.eq(SEQ_CONTEXT[ctx])]
        E = E.drop_duplicates(["sequence_id", "trace"]); F = F.drop_duplicates(["sequence_id", "trace"])
        e = E.groupby(["cluster_label", "session_id", "trace"]).performance.mean().unstack().reindex(columns=["rewarded_common","punished_common"])
        f = F.groupby(["cluster_label", "session_id", "trace"]).performance.mean().unstack().reindex(columns=["rare","post","pre"])
        m = pd.DataFrame({"E_rewarded": e.rewarded_common, "E_gap": e.punished_common - e.rewarded_common,
                          "F_rare": f.rare, "F_post_minus_pre": f.post - f.pre}).reset_index()
        out.append(m.assign(context=ctx))
    return pd.concat(out, ignore_index=True)


def autoscale(ax, lo, hi, zero=False):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    lo, hi = lo[np.isfinite(lo)], hi[np.isfinite(hi)]
    if not len(lo) or not len(hi):
        ax.text(.5, .5, "No supported estimates", transform=ax.transAxes, ha="center")
        return
    lo, hi = lo.min(), hi.max()
    if zero:
        lo, hi = min(lo, 0), max(hi, 0)
    pad = max((hi - lo) * .12, .01)
    ax.set_ylim(lo - pad, hi + pad)


def plot_interval_line(ax, x, point, lo, hi, *, capsize, elinewidth, **style):
    """Draw the stored endpoints even when the interval excludes its point estimate."""
    x, point, lo, hi = (np.asarray(values, float) for values in (x, point, lo, hi))
    ax.plot(x, point, **style)
    valid = np.isfinite(lo) & np.isfinite(hi)
    if valid.any():
        midpoint = (lo[valid] + hi[valid]) / 2
        halfwidth = (hi[valid] - lo[valid]) / 2
        ax.errorbar(x[valid], midpoint, yerr=halfwidth, fmt="none",
                    ecolor=style["color"], capsize=capsize, elinewidth=elinewidth)


def line_panel(ax, frame, groups, zero=False):
    """frame rows: key/mean/sem/n/window_center; groups: (key,label,color,marker)."""
    lo, hi = [], []
    for key, label, color, marker in groups:
        e = frame[frame.key.eq(key) & frame.n.ge(MIN_EVENTS)].sort_values("window_center")
        if e.empty:
            continue
        ax.errorbar(e.window_center, e["mean"], yerr=e["sem"].fillna(0), color=color, marker=marker, ms=4.5, lw=1.6, capsize=2, elinewidth=1, label=label)
        lo.append((e["mean"] - e["sem"].fillna(0)).min()); hi.append((e["mean"] + e["sem"].fillna(0)).max())
    if lo:
        autoscale(ax, lo, hi, zero)
    if zero:
        ax.axhline(0, color=MUTED, lw=.8, ls="--")
    ax.set_xlim(2.5, 26.5); ax.set_xticks([4, 7, 10, 13, 16, 19, 22, 25]); ax.grid(axis="y")
    ax.set_xlabel("7-trial window centre (trial in block)")


# ---------------------------------------------------------------- report
def make_report(out, root, repetitions, scan_repetitions, k=5):
    global K
    K = int(k)
    seq = root / f"04_clusters_K{K}/sequence_performance"
    out = Path(out); t = out / "tables"
    obs = pd.read_csv(t / "block_age_observed.csv"); binary = pd.read_csv(t / "block_age_binary.csv")
    three = pd.read_csv(t / "block_age_three_phase.csv"); audit = pd.read_csv(t / "block_age_audit.csv")
    ev = load_sequences(root, seq); s = seq_summary(ev, seq); der = derived(ev, s); sm = session_metrics(ev)
    s.to_csv(t / "sequence_pooled_window_summary.csv", index=False); der.to_csv(t / "sequence_cross_cluster_derived.csv", index=False)
    sm.to_csv(t / "sequence_session_metrics.csv", index=False)
    comp = audit.groupby(["cluster", "subject"]).size().unstack(fill_value=0)
    comp_txt = "; ".join(f"C{c}: {int(r.sum())} sessions (" + ", ".join(f"{m} {int(v)}" for m, v in r.items() if v) + ")" for c, r in comp.iterrows())
    n_tr = binary.groupby("cluster").n_trials.first()
    smm = sm.drop(columns="session_id").groupby(["context", "cluster_label"]).agg(["mean", "sem", "count"])
    smm = smm.reindex(pd.MultiIndex.from_product([CONTEXTS, range(1, K+1)], names=smm.index.names))
    for metric in ("E_rewarded", "E_gap", "F_rare", "F_post_minus_pre"):
        smm[metric, "count"] = smm[metric, "count"].fillna(0)

    # results sentences (computed, not hand-written)
    scan = pd.read_csv(t / "block_age_scan.csv"); scan = scan[scan.W >= 2]; perf = pd.read_csv(t / "block_age_performance.csv")

    def ci(c, ctx, cond, col):
        src = binary if col == "contrast_mid" else three
        r = src[(src.cluster == c) & (src.context == ctx) & (src.condition == cond)].iloc[0]
        return r, f"{pp(r[col])} [{pp(r[col + '_lo'])}, {pp(r[col + '_hi'])}]"

    def interval_results(col):
        combinations = [(c, ctx, cond) for c in range(1, K+1) for ctx in CONTEXTS
                        for cond in ["common", "rare"]]
        supported, excludes_zero = 0, []
        for combination in combinations:
            row, _ = ci(*combination, col)
            lo, hi = row[col + "_lo"], row[col + "_hi"]
            if np.isfinite(lo) and np.isfinite(hi):
                supported += 1
                if lo > 0 or hi < 0:
                    excludes_zero.append(combination)
        return supported, excludes_zero
    res_age = []
    for col, lab in [("contrast_mid", f"PRIMARY last {LAST} - reference 9-15"), ("contrast", f"Secondary last {LAST} - early 5-8")]:
        supported, ex = interval_results(col)
        res_age.append(f"{lab}, all blocks, change in P(opposite) in pp (common = error rate | rare = accuracy): " + "; ".join(f"C{c} {ci(c, 'All', 'common', col)[1]} | {ci(c, 'All', 'rare', col)[1]}" for c in range(1, K+1))
                       + f". Intervals excluding zero (of {supported} available): " + (", ".join(f"C{c} {ctx} {cond} ({'+' if ci(c, ctx, cond, col)[0][col + '_lo'] > 0 else '-'})" for c, ctx, cond in ex) if ex else "none") + ".")
    sa = scan[scan.context.eq("All")].pivot(index=["cluster", "W"], columns="measure", values="mean")
    pairs = {c: sa.loc[c, ["common", "rare"]].dropna() for c in range(1, K+1)}
    res_age.append(f"Window scan (late = last W = 2..{max(SCAN_W)} trials vs 9-15, all blocks): number of supported W with BOTH common errors and rare accuracy higher late: "
                   + ", ".join(f"C{c} {(p.gt(0).all(axis=1)).sum()}/{len(p)}" for c, p in pairs.items()) + ".")
    a = smm.loc["All"]
    res_seq = ["Block-collapsed sequence measures (all blocks): " + "; ".join(
        f"C{c}: rare acc {a.loc[c, ('F_rare', 'mean')]:.2f}, punished-rewarded gap {pp(a.loc[c, ('E_gap', 'mean')])} pp, post-pre {pp(a.loc[c, ('F_post_minus_pre', 'mean')])} pp" for c in range(1, K+1)) + "."]

    with PdfPages(out / "all_clusters_block_age_and_sequence_report.pdf") as pdf:
        # ---- page 1: question / method / results
        fig = plt.figure(figsize=(16, 10.5))
        fig.text(.06, .94, f"Block-duration awareness and sequence dynamics across the {K} standalone-NLL share K-means clusters (K={K})", fontsize=19, weight="bold", color=INK)
        fig.text(.06, .905, f"{len(audit)} assigned M5 held-out sessions across {audit.subject.nunique()} mice, standalone-NLL share K-means K={K} (C1 = highest mean sensory share). Sessions are the unit of averaging.", fontsize=10, color=MUTED)
        blocks = [
            ("Question", [
                "Do choices drift toward the opposite block near the end of a complete biased block? Cluster numbers refer to the new M5 partition.",
                f"A. Block position: near the end of a block, does the current-block bias weaken? P(choose the opposite block's side) is the error rate on common stimuli and the accuracy on rare stimuli, so anticipation predicts BOTH to rise in the last trials: common accuracy falls and rare accuracy rises. Which window size shows it, and in which clusters?",
                "B. Sequence dynamics: how do outcome-driven (rewarded vs punished common) and rare-trial-driven (common-rare-common) performance evolve across the block in each cluster, and how do these patterns differ between clusters?"]),
            ("Method", [
                f"Cohort: {comp_txt}. Every session was re-joined to the original raw CSVs. Page 2: accuracy on neutral-block, common and rare trials by stimulus category (all non-warm-up valid choices).",
                f"A. Windows follow the reference report: early = trials 5-8, reference = trials 9-15, late = last {LAST} trials. Complete biased blocks must have at least {MIN_COMPLETE_LENGTH} trials for the primary comparison. For the scan, eligibility is checked at each width, so wider windows can use fewer blocks. Within each session x block direction x exact-duration cell, each window receives the same weight (the smallest count). Adjusted estimates use penalized logistic regression with stimulus cells, session/side offsets, five lags of action/WSLS/reward/missing, slow history tails, session progress and block order. Window terms are pooled across mice and split by block direction and common/rare stimulus. Intervals use {repetitions:,} moving-block refits for adjusted contrasts and {scan_repetitions:,} session bootstraps for the window scan. Estimates without support remain unavailable.",
                f"B. Published K{K} sequence events (complete adjusted blocks). E: C-C-C, correctness after rewarded or punished middle common. F: C-C-R-C, pre / rare / post correctness. 7-trial windows, step 3; windows with < {MIN_EVENTS} events not drawn; pooled event SEM. Derived: punished - rewarded gap and paired post - pre."]),
            ("Results", res_age + res_seq + [
                "Interpretation: only a joint rise (common errors up AND rare accuracy up) indicates weakening block bias; both falling = stronger bias, opposite signs = a change in accuracy/engagement rather than in the block prior. Several window sizes were examined, so single intervals are optimistic; the conclusion rests on a consistent sign pattern across W, not on one window. Exploratory, conditional on these sessions (same choices produced the labels); not population tests."]),
        ]
        y = .86
        for head, paras in blocks:
            fig.text(.06, y, head, fontsize=13, weight="bold", color=INK); y -= .03
            for ptxt in paras:
                lines = textwrap.wrap(ptxt, 205)
                fig.text(.075, y, "\n".join(lines), fontsize=9.1, color=INK, va="top", linespacing=1.35)
                y -= .0185 * len(lines) + .012
            y -= .01
        fig.text(.06, .02, f"Pages: 2 neutral/common/rare | 3 observed profiles | 4 adjusted profiles | 5 block-end contrasts | 6 window scan | 7-{6+K} sequences per cluster | {7+K}-{9+K} cross-cluster sequences | {10+K} sequence summary", fontsize=8.5, color=MUTED)
        pdf.savefig(fig); plt.close(fig)

        # ---- page 2: neutral / common / rare performance
        fig = plt.figure(figsize=(18, 11))
        fig.text(.05, .955, "Performance on neutral, common and rare trials, by cluster", fontsize=17, weight="bold", color=INK)
        fig.text(.05, .92, "Accuracy on short-category and long-category trials. Neutral = the unbiased block at session start; common / rare = stimuli matching / opposing the current biased block. Equal-session mean +/- between-session SEM, mice pooled.", fontsize=9.5, color=MUTED)
        gs = fig.add_gridspec(2, max(K, 4), left=.05, right=.98, top=.86, bottom=.08, hspace=.38, wspace=.32, height_ratios=[1.25, 1])
        conds = ["Neutral", "Common", "Rare"]; TT = {"Short": ("#0f9d58", "o"), "Long": ("#5e4fa2", "o")}
        ax = fig.add_subplot(gs[0, :3]); lo, hi = [], []
        for c in range(1, K+1):
            for tt, fill in [("Short", True), ("Long", False)]:
                g = perf[(perf.cluster == c) & (perf.trial_type == tt)].set_index("condition").reindex(conds)
                x = np.arange(3) + (c - (K + 1) / 2) * .13 + (-.03 if tt == "Short" else .03)
                ax.errorbar(x, g["mean"], yerr=g["sem"], color=COLORS[c], marker=MARKERS[c], ms=7, lw=1.2, capsize=2, ls="-" if fill else ":",
                            mfc=COLORS[c] if fill else "white", mew=1.5, label=f"{NAMES[c]} | {tt.lower()} trials")
                lo.append((g["mean"] - g["sem"].fillna(0)).min())
                hi.append((g["mean"] + g["sem"].fillna(0)).max())
        autoscale(ax, lo, hi); ax.set_xticks(range(3), conds, fontsize=11); ax.grid(axis="y"); ax.set_xlim(-.5, 2.5)
        ax.set_ylabel("Performance (mean +/- SEM)"); ax.set_title("All clusters superimposed (filled / solid = short trials, open / dotted = long trials)")
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8, ncol=1)
        for c in range(1, K+1):
            ax = fig.add_subplot(gs[1, c - 1]); lo, hi = [], []
            for k, tt in enumerate(["Short", "Long"]):
                g = perf[(perf.cluster == c) & (perf.trial_type == tt)].set_index("condition").reindex(conds)
                n = int(g.n_trials.sum())
                ax.errorbar(np.arange(3) + (k - .5) * .2, g["mean"], yerr=g["sem"], fmt="o", color=TT[tt][0], ms=7, capsize=3, lw=1.6, label=f"{tt} trials (n={n})")
                lo.append((g["mean"] - g["sem"].fillna(0)).min())
                hi.append((g["mean"] + g["sem"].fillna(0)).max())
            autoscale(ax, lo, hi); ax.set_xticks(range(3), conds); ax.grid(axis="y"); ax.set_xlim(-.5, 2.5)
            ax.set_title(f"{NAMES[c]}\n{int(comp.loc[c].sum())} sessions", fontsize=9.5); ax.legend(loc="best", fontsize=7.5)
            if c == 1:
                ax.set_ylabel("Performance (mean +/- SEM)")
        foot(fig, "Valid non-warm-up choices in all blocks of these held-out sessions (incomplete final blocks and block trials 1-4 included). Each panel has its own y range (auto zoom). n = trials.")
        pdf.savefig(fig); plt.close(fig)

        # ---- pages 3/4: profiles
        for frame, title, sub, lo_col in [
            (obs, f"A1 | Observed behaviour: early (5-8), reference (9-15) and last {LAST} trials",
             f"Stimulus-balanced P(choose opposite-block side) per window. Common stimulus: this is the ERROR rate (1 - accuracy). Rare stimulus: this is the ACCURACY. Block-end anticipation predicts a rise in the last {LAST} trials on both.", None),
            (three, "A2 | Adjusted three-window profiles",
             "Model-standardized P(opposite-block choice) per window with stimulus mix and history held fixed. Error bars: 95% moving-block bootstrap intervals.", "lo")]:
            fig, axes = page(title, sub, 2, 3)
            for j, ctx in enumerate(CONTEXTS):
                for i, cond in enumerate(["common", "rare"]):
                    ax = axes[i, j]; lo, hi = [], []; ax.set_box_aspect(1)
                    for k, c in enumerate(range(1, K+1)):
                        x = np.arange(3) + (k - (K - 1) / 2) * .06
                        if lo_col is None:
                            g = frame[(frame.cluster == c) & (frame.context == ctx) & (frame.condition == cond)].set_index("phase").reindex(PHASES)
                            m, sem = g["mean"].to_numpy(), g["sem"].to_numpy()
                            lower, upper = m - sem, m + sem
                        else:
                            g = frame[(frame.cluster == c) & (frame.context == ctx) & (frame.condition == cond)].iloc[0]
                            m = np.array([g[p] for p in PHASES])
                            lower = np.array([g[f"{p}_lo"] for p in PHASES])
                            upper = np.array([g[f"{p}_hi"] for p in PHASES])
                        plot_interval_line(ax, x, m, lower, upper, color=COLORS[c],
                                           marker=MARKERS[c], ms=5, lw=1.6, capsize=2,
                                           elinewidth=1.6, label=NAMES[c])
                        lo.extend(np.r_[m, lower])
                        hi.extend(np.r_[m, upper])
                    autoscale(ax, lo, hi); ax.set_xticks(range(3), PHASES); ax.grid(axis="y")
                    ax.set_title(f"{CTX_LABEL[ctx]}\n{cond} stimulus", fontsize=9.5); ax.set_xlabel("Window in block")
                    ax.set_ylabel("P(opposite) = error rate" if cond == "common" else "P(opposite) = accuracy")
            h, l = axes[0, 0].get_legend_handles_labels()
            fig.subplots_adjust(top=.79)
            fig.legend(h, l, loc="lower center", bbox_to_anchor=(.52, .83), ncol=K, fontsize=8.5)
            foot(fig, "Equal-session means within each cluster (mice pooled). Each panel has its own y range (auto zoom). "
                 + ("Error bars: between-session SEM. Trial weights equalize stimulus cells across the three windows." if lo_col is None else "Lines are descriptive; contrasts with intervals are on the next page."))
            pdf.savefig(fig); plt.close(fig)

        # ---- page 5: forest
        cmp = [("contrast_mid", f"Last {LAST} - ref 9-15", binary), ("contrast", f"Last {LAST} - early 5-8", three)]
        fig, axes = page(f"A3 | Block-end contrasts: last {LAST} trials vs reference (9-15) and vs early (5-8)",
                         f"Change in P(opposite-block choice), adjusted for stimulus and observed history, matched stimulus composition. Common: positive = more errors late. Rare: positive = more correct late. Anticipation predicts positive on BOTH. Primary = vs 9-15 (settled); vs 5-8 also contains settling into the block.", 3, 4, size=(18, 11.5))
        for i, ctx in enumerate(CONTEXTS):
            for j, (cond, (col, lab, src)) in enumerate([(cd, cm) for cd in ["common", "rare"] for cm in cmp]):
                ax = axes[i, j]
                g = src[(src.context == ctx) & (src.condition == cond)].set_index("cluster").reindex(range(1, K+1))
                for c in range(1, K+1):
                    r = g.loc[c]; yy = K - c
                    ax.plot([100 * r[col + "_lo"], 100 * r[col + "_hi"]], [yy, yy], color=COLORS[c], lw=2)
                    ax.plot(100 * r[col], yy, marker=MARKERS[c], color=COLORS[c], ms=7)
                    if np.isfinite(r[col]):
                        ax.text(100 * r[col], yy + .22, f"{pp(r[col])}", ha="center", fontsize=7.5, color=INK)
                ax.axvline(0, color=MUTED, ls="--", lw=.8)
                autoscale(ax, 100 * np.r_[g[col], g[col + "_lo"]],
                          100 * np.r_[g[col], g[col + "_hi"]], zero=True)
                ax.set_xlim(*ax.get_ylim()); ax.set_ylim(-.6, K - .3)
                ax.set_yticks(range(K), [f"C{c} (n={int(g.loc[c].n_sessions)})" for c in range(K, 0, -1)], fontsize=8.5)
                ax.set_title(f"{CTX_SHORT[ctx]} | {cond} ({'error rate' if cond == 'common' else 'accuracy'}) | {lab}", fontsize=9); ax.set_xlabel("Difference (percentage points)"); ax.grid(axis="x")
        rare_n = obs[(obs.context == "All") & (obs.condition == "rare")].pivot(index="cluster", columns="phase", values="n_trials")
        foot(fig, f"n = sessions with matched support. 95% intervals: {repetitions:,} moving-block bootstrap refits (groups of 3 neighbouring blocks within session); "
             "primary pair from the reference-vs-last model, secondary pair from the three-window model. Rare trials early / reference / last: " + ", ".join(f"C{c} {int(rare_n.loc[c, PHASES[0]])}/{int(rare_n.loc[c, PHASES[1]])}/{int(rare_n.loc[c, PHASES[2]])}" for c in range(1, K+1))
             + ". Exploratory, conditional on these sessions; not a population test.")
        pdf.savefig(fig); plt.close(fig)

        # ---- page 6: window-size scan
        fig, axes = page("A4 | Window-size scan: last W trials vs trials 9-15",
                         "Each point: equal-session mean change in stimulus-balanced P(opposite-block choice) from trials 9-15 to the last W trials. W = 2..7 are shown, and W = 1 is tabulated. The anticipation index averages the common and rare changes. Inspect both components to establish their signs. Error bars: 95% session-bootstrap intervals.", 3, 3, size=(18, 11.5))
        meas = [("common", "Common: change in error rate"), ("rare", "Rare: change in accuracy"), ("index", "Anticipation index (common + rare) / 2")]
        for i, ctx in enumerate(CONTEXTS):
            for j, (m, lab) in enumerate(meas):
                ax = axes[i, j]; lo, hi = [], []
                for c in range(1, K+1):
                    g = scan[(scan.cluster == c) & (scan.context == ctx) & (scan.measure == m)].sort_values("W")
                    x = g.W + (c - (K + 1) / 2) * .08
                    plot_interval_line(ax, x, 100 * g["mean"], 100 * g.lo, 100 * g.hi,
                                       color=COLORS[c], marker=MARKERS[c], ms=5, lw=1.5,
                                       capsize=2, elinewidth=.9, label=NAMES[c])
                    lo.extend(100 * np.r_[g["mean"], g.lo])
                    hi.extend(100 * np.r_[g["mean"], g.hi])
                autoscale(ax, lo, hi, zero=True); ax.axhline(0, color=MUTED, ls="--", lw=.8)
                ax.axvspan(LAST - .45, LAST + .45, color="#e4e3de", alpha=.6, zorder=0)
                ax.set_xticks(list(range(2, max(SCAN_W) + 1))); ax.set_xlabel("Late window: last W trials of the block"); ax.set_ylabel("Change (percentage points)")
                ax.set_title(f"{CTX_SHORT[ctx]} | {lab}"); ax.grid(axis="y")
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.subplots_adjust(top=.79); fig.legend(h, l, loc="lower center", bbox_to_anchor=(.52, .83), ncol=K, fontsize=8.5)
        foot(fig, f"Shaded column = W used on pages 3-5 (W = {LAST}). Y limits show both point estimates and intervals. Intervals are for each W separately; scanning several W makes any single interval optimistic, so read the consistency of the sign across W. Unadjusted for history (balanced observed changes); adjusted estimates for W = {LAST} are on page 5.")
        pdf.savefig(fig); plt.close(fig)

        # ---- pages 5-9: per-cluster pooled sequences
        for c in range(1, K+1):
            fig, axes = page(f"B{c} | {NAMES[c]}: sequence performance, mice pooled",
                             f"Cluster {c}: {int(comp.loc[c].sum())} sessions. Short blocks = short stimulus common; long blocks = long stimulus common. Top: C-C-C target correctness after a rewarded vs punished middle common trial. Bottom: correctness of the common trial before a rare, the rare trial, and the common trial after it.", 2, 3)
            for j, ctx in enumerate(CONTEXTS):
                for i, kind in enumerate(["E", "F"]):
                    f = s[(s.cluster == c) & (s.context == ctx) & (s.panel == kind)].rename(columns={"trace": "key"})
                    line_panel(axes[i, j], f, [(k, l, col, "o") for k, l, col in TRACES[kind]])
                    axes[i, j].set_title(f"{CTX_SHORT[ctx]} | {'E: after rewarded/punished common' if kind == 'E' else 'F: common-rare-common'}"); axes[i, j].set_ylabel("P(correct)")
                    axes[i, j].legend(loc="best")
            foot(fig, f"Pooled event mean +/- event SEM. Windows with < {MIN_EVENTS} events are not drawn. Auto y range per panel. Complete adjusted blocks only, final block excluded; whole sequence must fit the 7-trial window (step 3, centres <= 25).")
            pdf.savefig(fig); plt.close(fig)

        # ---- pages 10-12: cross-cluster comparison
        groups = [(c, NAMES[c], COLORS[c], MARKERS[c]) for c in range(1, K+1)]
        for ctx in CONTEXTS:
            fig, axes = page(f"B{K+1} | Cross-cluster sequence dynamics: {CTX_LABEL[ctx]}",
                             "Same measures, one line per cluster. The cluster labels refer to the M5 partition. Compare the observed profiles across groups.", 2, 4, size=(18, 10.5))
            spec = [("E", "rewarded_common", "E | after rewarded common", "P(correct)"), ("E", "punished_common", "E | after punished common", "P(correct)"), (None, "E_gap", "E | punished - rewarded", "Difference in P(correct)"), None,
                    ("F", "pre", "F | common before rare", "P(correct)"), ("F", "rare", "F | rare trial", "P(correct)"), ("F", "post", "F | common after rare", "P(correct)"), (None, "F_post_minus_pre", "F | post - pre (paired)", "Difference in P(correct)")]
            for ax, sp in zip(axes.ravel(), spec):
                if sp is None:
                    ax.axis("off"); continue
                kind, key, title, ylabel = sp
                if kind is None:
                    f = der[(der.context == ctx) & (der.metric == key)].rename(columns={"cluster": "key"})
                    line_panel(ax, f, groups, zero=True)
                else:
                    f = s[(s.context == ctx) & (s.panel == kind) & (s.trace == key)].rename(columns={"cluster": "key"})
                    line_panel(ax, f, groups)
                ax.set_title(title); ax.set_ylabel(ylabel)
            h, l = axes[0, 0].get_legend_handles_labels()
            axes[0, 3].legend(h, l, loc="center left", fontsize=9, title="Cluster", title_fontsize=9)
            foot(fig, f"Pooled event mean +/- SEM; gap SE combines both traces' SEM; post - pre is paired within each sequence. Windows with < {MIN_EVENTS} events are not drawn. Auto y range per panel; dashed line = no difference.")
            pdf.savefig(fig); plt.close(fig)

        # ---- page 13: collapsed summary
        fig, axes = page(f"B{K+2} | Block-collapsed sequence summary per cluster",
                         "Each session contributes one value per measure (unique sequences, not windows); dots = equal-session mean, bars = between-session SEM. This is the session-level counterpart of the window curves.", 3, 4, size=(18, 11))
        mets = [("E_rewarded", "P(correct) after rewarded common"), ("E_gap", "Punished - rewarded gap"), ("F_rare", "Rare-trial accuracy"), ("F_post_minus_pre", "Post - pre rare (paired)")]
        for i, ctx in enumerate(CONTEXTS):
            for j, (m, lab) in enumerate(mets):
                ax = axes[i, j]; lo, hi = [], []
                for c in range(1, K+1):
                    r = smm.loc[(ctx, c), m]
                    if np.isfinite(r["mean"]):
                        sem = r["sem"] if np.isfinite(r["sem"]) else None
                        ax.errorbar(c, r["mean"], yerr=sem, marker=MARKERS[c], color=COLORS[c],
                                    ms=7, capsize=3, lw=1.6)
                        lo.append(r["mean"] - (sem or 0))
                        hi.append(r["mean"] + (sem or 0))
                autoscale(ax, lo, hi, zero=m in ("E_gap", "F_post_minus_pre"))
                if m in ("E_gap", "F_post_minus_pre"):
                    ax.axhline(0, color=MUTED, ls="--", lw=.8)
                ax.set_xticks(range(1, K+1), [f"C{c}\n(n={int(smm.loc[(ctx, c), (m, 'count')])})" for c in range(1, K+1)]); ax.set_xlim(.5, K + .5)
                ax.set_title(f"{CTX_LABEL[ctx].split(' (')[0]} | {lab}"); ax.grid(axis="y")
        foot(fig, "n = sessions contributing. Auto y range per panel.")
        pdf.savefig(fig); plt.close(fig)

    (out / "README.md").write_text(
        f"# All K{K} clusters (standalone-NLL share K-means): block age and sequence dynamics\n\n"
        f"Single report: `all_clusters_block_age_and_sequence_report.pdf` ({10+K} pages). C1 = highest mean sensory share.\n\n"
        f"- Page 2: neutral/common/rare accuracy by short/long trials, all clusters superimposed and each alone.\n- Pages 3-6: block-position analysis (early 5-8, reference 9-15, last 5 trials of each complete block; stimulus-balanced; window-size scan W=1-7) for all {K} clusters, mice pooled, All/Short/Long blocks.\n"
        f"- Pages 7-{10+K}: K{K} sequence performance pooled over mice per cluster (auto y), and the cross-cluster comparison.\n\n"
        "`tables/` holds every plotted number. Reproduce: `python -m post_analysis.standalone_nll_kmeans`.\n"
        f"The primary comparison requires complete biased blocks of at least {MIN_COMPLETE_LENGTH} trials. At scan width W, blocks must have at least 15 + W trials so the reference and late windows do not overlap. Scan support can change with W. Unsupported cells are blank.\n\n"
        "Reuses `post_analysis/cluster3_block_age` (history features, fit, bootstrap) unchanged; age terms are pooled over mice and split by block direction.\n")
