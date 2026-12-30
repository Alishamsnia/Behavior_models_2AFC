"""Single 7-page PDF, pooled over MC06 + MC07 + MC08: held-out sessions vs all sessions.

  1  held-out sessions   raw behavior: mouse vs the four models' averaged P(long) / P(correct)
  2  held-out sessions   mean |mouse − model| (absolute difference per trial, then averaged)
  3  held-out sessions   mean (mouse − model) (signed difference, averaged)
  4  all sessions        raw behavior
  5  all sessions        mean |mouse − model|
  6  all sessions        mean (mouse − model)
  7  all sessions        Figure 25 panel A: ranking of all 13 models by equal-session mean NLL

Pages 1-6 show psychometric bins (all / short / long blocks) and block transitions only. Behavior pages use the
panel code of four_models_superimposed_test_sessions.py unchanged (without its mouse − model strip); difference
pages are those of four_models_trial_difference_pooled_onepagers.py.

"Held-out" = the test session of each sliding window. "All sessions" = every trial instance of every window and
split role (train + validation + test); a session used for training appears in several windows (in-sample
predictions), each window's copy is kept as its own session instance for event alignment. Every model / mouse /
role is checked against pooled_metrics.csv (trial count and mean NLL) before plotting.

Page 7: each model's NLL per unique session = mean over all of that session's trial instances (all windows and
roles); the marker is the equal-session mean over all unique sessions. Hollow grey rings mark the held-out value
(equal-session mean over the 92 test sessions, i.e. the original Figure 25 panel A) for reference.

Output: results_post_analysis/expanded_model_comparison/pooled/full_model_test_sessions/four_models_superimposed/
          four_models_heldout_and_all_sessions_report.pdf
        plus four_models_all_sessions_ranking.csv (page 7 numbers)

Run from the repo root:  python -m post_analysis.expanded_model_comparison.four_models_heldout_and_all_sessions_report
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

import post_analysis.expanded_model_comparison.four_models_trial_difference_pooled_onepagers as onepage
from post_analysis.expanded_model_comparison import block_bootstrap_figures as bbf
from post_analysis.expanded_model_comparison.action_history_disentangled import TRIAL_RANGE, collect_events
from post_analysis.expanded_model_comparison.collect import _window_directories
from post_analysis.expanded_model_comparison.config import GROUP_COLOR, MODEL_BY_ID, MODEL_ORDER
from post_analysis.expanded_model_comparison.four_models_superimposed_test_sessions import (
    MODELS,
    OUT_DIR,
    event_panel,
    event_row,
    load_subject_all_models,
    psychometric_panel,
)
from post_analysis.expanded_model_comparison.full_model_test_sessions import (
    ANALYSIS_ROOT,
    LEGEND_LINE_PT,
    NLL_COL,
    SUBJECTS,
    result_root,
    valid_trials,
)

PDF_NAME = "four_models_heldout_and_all_sessions_report.pdf"
FIG_W = 4 * 5.6 + 3 * 1.35 + 2.2  # same width as the difference pages
PANEL = 5.6
MAIN_H = {"psy": PANEL, "trn": 3.4}
H_GAP = {"psy": 1.5, "trn": 1.35}
GROUP_NAMES = {
    "wsls": "Win-stay/lose-shift only",
    "action": "Action history only",
    "m0": "Sensory only",
    "m1_history": "Sensory + choice-history kernel",
    "m1_bias": "Sensory + single-trial bias",
    "m2_switch": "Sensory + learned block inference",
    "m2_bias": "Sensory + block inference + single-trial bias",
}


def noop(*_args, **_kwargs):
    return None


# ----------------------------------------------------------------------------- pages 1 and 4: raw behavior
def behavior_page(df, trans, scope_text):
    top_space, row_head, row_foot = 1.6, 2.6, 0.9
    keys = ["psy", "trn"]
    row_h = [row_head + MAIN_H[k] + row_foot for k in keys]
    starts = [top_space + sum(row_h[:k]) for k in range(2)]
    fig_h = top_space + sum(row_h)
    fig = plt.figure(figsize=(FIG_W, fig_h))

    def slots(n, key):
        w, gap, h = PANEL, H_GAP[key], MAIN_H[key]
        x0 = (FIG_W - (n * w + (n - 1) * gap)) / 2
        top = starts[keys.index(key)] + row_head
        out = []
        for k in range(n):
            left = x0 + k * (w + gap)
            gs = GridSpec(2, 1, figure=fig, height_ratios=[h, 0.001], hspace=0, left=left / FIG_W,
                          right=(left + w) / FIG_W, top=1 - top / fig_h, bottom=1 - (top + h + 0.001) / fig_h)
            out.append((gs[0], gs[1]))
        return out

    def drop_strip(fig, n0, xlabel):
        new = fig.axes[n0:]
        ax, strip = new[0], new[1]
        fig.delaxes(strip)
        ax.tick_params(labelbottom=True)
        for label in ax.get_xticklabels():
            label.set_visible(True)
        ax.set_xlabel(xlabel, fontsize=10)
        return ax

    def header(k, text):
        fig.text(0.5, 1 - (starts[k] + 0.15) / fig_h, text, ha="center", va="top", fontsize=14, fontweight="bold")

    d = df[valid_trials(df) & df.warm_up.eq(0)]
    subsets = [("All blocks", d), ("Short block", d[d.true_block.eq("S")]), ("Long block", d[d.true_block.eq("L")])]
    for (main, strip), (title, sub) in zip(slots(3, "psy"), subsets):
        n0 = len(fig.axes)
        psychometric_panel(fig, main, strip, sub, title, noop)
        ax = drop_strip(fig, n0, "Stimulus duration (s)")
        ax.set_title(title, fontsize=11, pad=14 + LEGEND_LINE_PT * (1 + len(MODELS)))
    header(0, "Psychometric curves  ·  mouse choices vs each model's averaged P(long)")

    combos = [("S2L", 0), ("S2L", 1), ("L2S", 0), ("L2S", 1)]
    for j, ((main, strip), (kind, cat)) in enumerate(zip(slots(4, "trn"), combos)):
        rows = trans[(trans.kind == kind) & (trans.category == cat)]
        title = f"{'Short→Long' if kind == 'S2L' else 'Long→Short'} · {'short' if cat == 0 else 'long'} trials"
        n0 = len(fig.axes)
        event_panel(fig, main, strip, rows, title, list(TRIAL_RANGE), "", noop, all_rows=trans[trans.kind == kind])
        ax = drop_strip(fig, n0, "Trial relative to adjusted block transition")
        if j == 0:
            ax.set_ylabel("P(correct)", fontsize=10)
    header(1, "Block transitions  ·  mouse accuracy vs each model's averaged P(correct)  (grey, right axis: rare-trial rate)")

    fig.suptitle(f"Pooled (MC06 + MC07 + MC08) — raw behavior: mouse vs four full models\n{scope_text}",
                 fontsize=14, fontweight="bold", y=1 - 0.2 / fig_h, va="top")
    return fig


def scope_text(df, scope):
    ok = df[valid_trials(df)]
    if scope == "heldout":
        n = ok[["subject", "session_id"]].drop_duplicates().shape[0]
        return f"HELD-OUT test sessions ({n} sessions, {len(ok):,} evaluated trials)"
    roles = ok.split_role.value_counts()
    return (f"ALL sessions: train + validation + test trial instances of every sliding window "
            f"({ok[['subject', 'session_original']].drop_duplicates().shape[0]} unique sessions, "
            f"{ok[['subject', 'session_id']].drop_duplicates().shape[0]} session instances, {len(ok):,} trial instances = "
            f"{roles.get('train', 0):,} train + {roles.get('validation', 0):,} validation + {roles.get('test', 0):,} test; "
            "the mouse legend counts session instances)")


# ----------------------------------------------------------------------------- page 7: ranking on all sessions
def session_nll_all_models() -> pd.DataFrame:
    """One row per (model, subject, unique session, role scope) with mean NLL over its evaluated trial instances."""
    cols = ["session_id", "trial_index", "split_role", "model_evaluated", "choice_long", NLL_COL]
    rows = []
    for model_id in MODEL_ORDER:
        spec = MODEL_BY_ID[model_id]
        for subject in SUBJECTS:
            frames = [pd.read_csv(d / "trial_predictions.csv", usecols=cols)
                      for _, d in sorted(_window_directories(result_root(spec, subject)).items())]
            df = pd.concat(frames, ignore_index=True)
            df["model_evaluated"] = df.model_evaluated.astype(bool)
            onepage.check_roles(spec, subject, df)
            ok = df[valid_trials(df)]
            for scope, part in (("all", ok), ("heldout", ok[ok.split_role.eq("test")])):
                g = part.groupby("session_id")[NLL_COL].agg(["mean", "size"]).reset_index()
                g["model_id"], g["subject"], g["scope"] = model_id, subject, scope
                rows.append(g)
        print("ranking data:", model_id, flush=True)
    return pd.concat(rows, ignore_index=True)


def ranking_page(sessions: pd.DataFrame):
    means = sessions.groupby(["scope", "model_id"])["mean"].mean().unstack("scope")
    counts = sessions.groupby(["scope", "model_id"]).session_id.size().unstack("scope")
    if counts["all"].nunique() != 1 or counts["heldout"].nunique() != 1:
        raise ValueError("models do not cover the same sessions")
    n_all, n_held = int(counts["all"].iloc[0]), int(counts["heldout"].iloc[0])
    if n_held != 92:
        raise ValueError(f"expected 92 held-out sessions, found {n_held}")
    order = means["all"].sort_values().index.tolist()
    table = means.loc[order].rename(columns={"all": "all_sessions_equal_session_mean_nll",
                                             "heldout": "heldout_equal_session_mean_nll"})
    table.insert(0, "label", [MODEL_BY_ID[m].short_label for m in order])
    table.to_csv(OUT_DIR / "four_models_all_sessions_ranking.csv")

    style = {"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_axes((0.36, 0.30, 0.42, 0.42 * 14 / 10))
        y = np.arange(len(order))
        for yi, m in zip(y, order):
            ax.scatter(means.loc[m, "all"], yi, s=70, color=MODEL_BY_ID[m].color, zorder=3, linewidths=0)
            ax.scatter(means.loc[m, "heldout"], yi, s=70, facecolors="none", edgecolors="0.55", linewidths=1.1, zorder=2)
            ax.text(means["all"].max() + 0.012, yi, f"{means.loc[m, 'all']:.4f}", va="center", fontsize=8, color="0.25")
        ax.set_yticks(y, [bbf._model_label(m, 44) for m in order], fontsize=8.5)
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.grid(axis="y", color="#bbbbbb", linewidth=0.4, linestyle=(0, (3, 3)))
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Equal-session mean NLL (nats/choice; lower is better)", fontsize=10)
        ax.set_xlim(right=means["all"].max() + 0.04)
        ax.set_title("A  Ranking on ALL sessions (pooled)", loc="left", fontweight="bold", fontsize=13)
        handles = [plt.Line2D([], [], marker="o", ls="", ms=7, mew=0, color=GROUP_COLOR[g], label=n)
                   for g, n in GROUP_NAMES.items() if any(MODEL_BY_ID[m].group == g for m in order)]
        handles += [plt.Line2D([], [], marker="o", ls="", ms=7, mfc="none", mec="0.55", label="held-out value (original panel A)")]
        leg = fig.legend(handles=handles, title="Model class (filled marker = all sessions)", loc="upper left",
                         bbox_to_anchor=(0.05, 0.24), fontsize=9, title_fontsize=9.5, frameon=True, edgecolor="#cccccc")
        leg.get_title().set_fontweight("bold")
        lines = [
            "Mice: 3 (MC06, MC07, MC08)",
            f"All sessions: {n_all} unique sessions (every window, train + validation + test)",
            "Per session: mean NLL over all its trial instances (a training session",
            "   appears in several windows; train/validation predictions are in-sample)",
            f"Marker = equal-session mean over the {n_all} sessions",
            f"Grey ring = equal-session mean over the {n_held} held-out test sessions",
            f"Best on all sessions: {MODEL_BY_ID[order[0]].short_label} ({means.loc[order[0], 'all']:.4f});",
            f"   runner-up: {MODEL_BY_ID[order[1]].short_label} ({means.loc[order[1], 'all']:.4f})",
            "Descriptive ranking only (no bootstrap test on this page)",
        ]
        leg2 = fig.legend([plt.Line2D([], [], ls="", marker="") for _ in lines], lines, title="Data", loc="upper left",
                          bbox_to_anchor=(0.50, 0.24), fontsize=9, title_fontsize=9.5, handlelength=0, handletextpad=0,
                          frameon=True, edgecolor="#cccccc", alignment="left")
        leg2.get_title().set_fontweight("bold")
    return fig


# ----------------------------------------------------------------------------- main
def main() -> None:
    held, allr = {}, {}
    for subject in SUBJECTS:
        held[subject] = load_subject_all_models(subject)
        allr[subject] = onepage.load_all_roles(subject)
        print("loaded", subject, flush=True)
    pages = []
    for scope, frames in (("heldout", held), ("all", allr)):
        trans = pd.concat([collect_events(frames[s], make_row=event_row)[0] for s in SUBJECTS], ignore_index=True)
        df = pd.concat(frames.values(), ignore_index=True)
        pages.append(("behavior", scope, df, trans))
        pages.append(("abs", scope, df, trans))
        pages.append(("signed", scope, df, trans))
    sessions = session_nll_all_models()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / PDF_NAME
    with PdfPages(pdf_path) as pdf:
        for kind, scope, df, trans in pages:
            fig = behavior_page(df, trans, scope_text(df, scope)) if kind == "behavior" else onepage.make_page(df, trans, kind, scope)
            pdf.savefig(fig)
            plt.close(fig)
            print("page:", kind, scope, flush=True)
        fig = ranking_page(sessions)
        pdf.savefig(fig)
        plt.close(fig)
    print("wrote", pdf_path, flush=True)


if __name__ == "__main__":
    main()
