"""Four-model superimposed figure, but with each model's prediction made binary like the mouse.

four_models_superimposed_test_sessions.py averages each model's per-trial probability. Here every
evaluated test trial gets one simulated choice per model, choice_long ~ Bernoulli(P_model(long)),
and those 0/1 choices (and the 0/1 correctness they imply) are averaged with exactly the same bins,
fits, event alignment and SEM as the mouse's own choices. Draws are made per subject with a fixed
seed, so the pooled page is the concatenation of the per-mouse draws and reruns are identical.
Legend NLL is still the model's likelihood of the mouse's choices (from the probabilities).

Psychometric and rare-trial main axes are square; block-transition main axes stay elongated (wider than tall).

Output (same directory as the probability version, different names):
  results_post_analysis/expanded_model_comparison/pooled/full_model_test_sessions/four_models_superimposed/
    four_models_superimposed_binary_test_sessions.pdf
    four_models_binary_legend_counts_and_nll.csv
    four_models_binary_simulated_choices.csv

--mode threshold50 instead makes each trial's model choice deterministic: long if P_model(long) > 0.5,
short otherwise (ties at exactly 0.5 go to short and are counted in the printout). The model's
P(long) still moves trial by trial with stimulus and history, so the averaged curves are not steps.
Its outputs use "threshold50" in place of "binary" in the three file names above.

Run from the repo root:
  python -m post_analysis.expanded_model_comparison.four_models_superimposed_binary_test_sessions                    # sampled
  python -m post_analysis.expanded_model_comparison.four_models_superimposed_binary_test_sessions --mode threshold50 # 0.5 cut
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

from post_analysis.expanded_model_comparison.action_history_disentangled import RARE_RANGE, TRIAL_RANGE, collect_events
from post_analysis.expanded_model_comparison.four_models_superimposed_test_sessions import (
    MODELS,
    OUT_DIR,
    TRIAL_KEYS,
    event_panel,
    load_subject_all_models,
    psychometric_panel,
)
from post_analysis.expanded_model_comparison.full_model_test_sessions import LEGEND_LINE_PT, SUBJECTS, n_sessions, valid_trials

SEED = 20261111
MODEL_IDS = list(MODELS)

# Page geometry in inches. Psychometric and rare-trial main axes are PANEL x PANEL (square); block-transition
# main axes keep the elongated shape, PANEL wide x TRN_H tall. Difference axes share the width.
PANEL, DIFF_H, DIFF_GAP = 5.6, 1.9, 0.12
TRN_H = 3.4
MAIN_H = {"psy": PANEL, "trn": TRN_H, "rar": PANEL}
H_GAP = {"psy": 1.3, "trn": 1.25, "rar": 1.3}
TOP_SPACE = 1.3   # suptitle
ROW_HEAD = 2.25   # row header + panel title + legend above each main axes
ROW_FOOT = 0.85   # x label below the difference axes
FIG_W = 4 * PANEL + 3 * H_GAP["trn"] + 1.6


MODES = {  # mode: (file tag, suptitle description)
    "sample": ("binary", f"one Bernoulli(P_model) choice per trial, seed {SEED}"),
    "threshold50": ("threshold50", "model choice = long if P_model(long) > 0.5 on that trial"),
}


def simulate_binary(df: pd.DataFrame, subject_index: int, mode: str = "sample") -> pd.DataFrame:
    """Replace each p_<model> by a 0/1 choice on evaluated trials; keep the probability as prob_<model>.

    mode "sample": one Bernoulli(p) draw. mode "threshold50": 1 if p > 0.5 else 0.

    The downstream panel and event code reads p_<model>; with 0/1 values it averages simulated
    choices instead of probabilities. Non-evaluated trials are excluded by valid_trials / event_row."""
    df = df.copy()
    for model_index, model_id in enumerate(MODEL_IDS):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, subject_index, model_index]))
        p = df[f"p_{model_id}"].to_numpy(float)
        draw = rng.random(len(df))
        choice = (p > 0.5) if mode == "threshold50" else (draw < p)
        df[f"prob_{model_id}"] = p
        df[f"p_{model_id}"] = np.where(np.isfinite(p), choice.astype(float), np.nan)
    return df


def event_row(r, subject, ev_id, kind, rel, rare=np.nan):
    """As in the probability version, but a model is correct (1/0) when its simulated choice matches the category."""
    ok = bool(r.model_evaluated) and r.choice_long in (0, 1)
    row = dict(subject=subject, session_id=r.session_id, trial_index=r.trial_index, event_id=f"{subject}_{ev_id}",
               kind=kind, rel=rel, category=int(r.category_long), valid=ok, rare=rare, bridge=False)
    if ok:
        row["mouse"] = float(float(r.choice_long) == r.category_long)
        for model_id in MODELS:
            row[f"correct_{model_id}"] = float(r[f"p_{model_id}"] == r.category_long)
            row[f"nll_{model_id}"] = float(r[f"nll_{model_id}"])
    return row


def panel_slot(fig, x0_in, y_top_in, fig_h, main_h):
    """A 2-row gridspec at absolute inch coordinates: PANEL-wide, main_h-tall main axes over a difference axes."""
    total = main_h + DIFF_GAP + DIFF_H
    gs = GridSpec(2, 1, figure=fig, height_ratios=[main_h, DIFF_H], hspace=DIFF_GAP / ((main_h + DIFF_H) / 2),
                  left=x0_in / FIG_W, right=(x0_in + PANEL) / FIG_W,
                  top=1 - y_top_in / fig_h, bottom=1 - (y_top_in + total) / fig_h)
    return gs[0], gs[1]


def row_slots(fig, n, gap, y_top_in, fig_h, main_h):
    width = n * PANEL + (n - 1) * gap
    x0 = (FIG_W - width) / 2
    return [panel_slot(fig, x0 + k * (PANEL + gap), y_top_in, fig_h, main_h) for k in range(n)]


def make_page(df, trans, rare, name, records, mode="sample"):
    keys = ["psy", "trn", "rar"]
    row_h = [ROW_HEAD + MAIN_H[k] + DIFF_GAP + DIFF_H + ROW_FOOT for k in keys]
    starts = [TOP_SPACE + sum(row_h[:k]) for k in range(3)]
    fig_h = TOP_SPACE + sum(row_h)
    fig = plt.figure(figsize=(FIG_W, fig_h))
    tops = [s + ROW_HEAD for s in starts]

    def header(k, text):
        fig.text(0.5, 1 - (starts[k] + 0.25) / fig_h, text, ha="center", va="top", fontsize=14, fontweight="bold")

    def recorder(section):
        def record(model_id, panel, sessions, events, unique, aligned, nll):
            records.append(dict(model_id=model_id, page=name, section=section, panel=panel, sessions=sessions, events=events,
                                trials_unique=unique, trials_aligned=aligned, nll_mean_per_trial=nll.mean(), nll_total=nll.sum()))
        return record

    d = df[valid_trials(df) & df.warm_up.eq(0)]
    subsets = [("All blocks", d), ("Short block", d[d.true_block.eq("S")]), ("Long block", d[d.true_block.eq("L")])]
    for (main, diff), (title, sub) in zip(row_slots(fig, 3, H_GAP["psy"], tops[0], fig_h, MAIN_H["psy"]), subsets):
        psychometric_panel(fig, main, diff, sub, title, recorder("psychometric"))
        # the error-bar legend handles are taller than line handles: lift the title clear of the legend
        fig.axes[-2].set_title(title, fontsize=11, pad=14 + LEGEND_LINE_PT * (1 + len(MODELS)))
    header(0, "Psychometric curves")

    combos = [("S2L", 0), ("S2L", 1), ("L2S", 0), ("L2S", 1)]
    for j, ((main, diff), (kind, cat)) in enumerate(zip(row_slots(fig, 4, H_GAP["trn"], tops[1], fig_h, MAIN_H["trn"]), combos)):
        rows = trans[(trans.kind == kind) & (trans.category == cat)]
        title = f"{'Short→Long' if kind == 'S2L' else 'Long→Short'} · {'short' if cat == 0 else 'long'} trials"
        ax = event_panel(fig, main, diff, rows, title, list(TRIAL_RANGE), "Trial relative to adjusted block transition",
                         recorder("block_transition"), all_rows=trans[trans.kind == kind])
        if j == 0:
            ax.set_ylabel("P(correct)", fontsize=10)
    header(1, "Block transitions")

    for j, ((main, diff), kind) in enumerate(zip(row_slots(fig, 2, H_GAP["rar"], tops[2], fig_h, MAIN_H["rar"]), ["rare_long", "rare_short"])):
        rows = rare[rare.kind == kind]
        title = "Rare long trial (in short block)" if kind == "rare_long" else "Rare short trial (in long block)"
        ax = event_panel(fig, main, diff, rows, title, list(RARE_RANGE), "Trial relative to rare trial", recorder("rare_trial"),
                         xticks=([-2, -1, 0, 1, 2], ["−2", "−1", "rare", "+1", "+2"]))
        if j == 0:
            ax.set_ylabel("P(correct)", fontsize=10)
    header(2, "Rare trials")

    ok = df[valid_trials(df)]
    fig.suptitle(f"{name} — mouse vs four full models (binary trial-wise choices), held-out test sessions\n"
                 f"sessions={n_sessions(ok)}, evaluated trials={len(ok):,}; {MODES[mode][1]}; "
                 f"NLL is from the model probabilities",
                 fontsize=15, fontweight="bold", y=1 - 0.3 / fig_h, va="top")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=list(MODES), default="sample")
    mode = parser.parse_args().mode
    tag = MODES[mode][0]
    data, trans, rare = {}, {}, {}
    for k, subject in enumerate(SUBJECTS):
        data[subject] = simulate_binary(load_subject_all_models(subject), k, mode)
        trans[subject], rare[subject] = collect_events(data[subject], make_row=event_row)
    pages = [(s, data[s], trans[s], rare[s]) for s in SUBJECTS]
    pooled = pd.concat(data.values(), ignore_index=True)
    pages.append(("Pooled (MC06 + MC07 + MC08)", pooled,
                  pd.concat(trans.values(), ignore_index=True), pd.concat(rare.values(), ignore_index=True)))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / f"four_models_superimposed_{tag}_test_sessions.pdf"
    records: list[dict] = []
    with PdfPages(pdf_path) as pdf:
        for name, df, tr, ra in pages:
            fig = make_page(df, tr, ra, name, records, mode)
            pdf.savefig(fig)
            plt.close(fig)
    pd.DataFrame(records).to_csv(OUT_DIR / f"four_models_{tag}_legend_counts_and_nll.csv", index=False)
    ok = pooled[valid_trials(pooled)]
    keep = ["subject"] + TRIAL_KEYS + ["duration_s", "category_long", "choice_long"]
    sims = ok[keep + [f"prob_{m}" for m in MODEL_IDS] + [f"p_{m}" for m in MODEL_IDS]]
    sims.rename(columns={f"p_{m}": f"sim_choice_long_{m}" for m in MODEL_IDS}).to_csv(
        OUT_DIR / f"four_models_{tag}_simulated_choices.csv", index=False)
    if mode == "threshold50":
        for m in MODEL_IDS:
            print(f"{m}: {int((ok[f'prob_{m}'] == 0.5).sum())} trials with P(long) exactly 0.5", flush=True)
    print("wrote", pdf_path, flush=True)


if __name__ == "__main__":
    main()
