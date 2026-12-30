"""Heatmap of per-session NLL for all 13 registry models on the held-out test sessions.

Rows: test sessions (chronological within each mouse; mice separated by a gap). Columns: every model in
MODEL_ORDER. Cell: mean per-trial NLL (nats/trial) over the session's evaluated test trials, the same
per-trial NLL as the global comparison (each model's subject total is checked against pooled_metrics.csv).
One shared color scale, lighter = lower NLL = better. The lowest NLL in each row is outlined and bold.
Below the map: sessions won and mean of session NLLs per model.

Output:
  results_post_analysis/expanded_model_comparison/pooled/full_model_test_sessions/all_models_session_nll/
    all_models_session_nll_heatmap.pdf / .png
    all_models_session_nll_heatmap_simple.pdf / .png   colors only, warm scale, no numbers
    all_models_session_nll_heatmap_simple_K5_order.pdf / .png   same, rows in the K5 cluster heatmap order
    all_models_session_nll_heatmap_simple_K5_order_four_clustering_models.pdf / .png   K5 order, the four clustering models only
    all_models_session_nll.csv

Run from the repo root:  python -m post_analysis.expanded_model_comparison.all_models_session_nll_heatmap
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
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

from post_analysis.expanded_model_comparison.config import MODEL_BY_ID, MODEL_ORDER
from post_analysis.expanded_model_comparison.full_model_test_sessions import (
    NLL_COL,
    OUT_ROOT,
    SUBJECTS,
    check_against_tables,
    load_subject,
    valid_trials,
)

OUT_DIR = OUT_ROOT / "all_models_session_nll"
CMAP = plt.get_cmap("Blues")
WARM = plt.get_cmap("YlOrRd")  # simple version: light yellow = low NLL, dark red = high NLL
MODEL_IDS = list(MODEL_ORDER)


def session_table() -> pd.DataFrame:
    per_model = []
    for model_id in MODEL_IDS:
        spec = MODEL_BY_ID[model_id]
        for subject in SUBJECTS:
            df = load_subject(spec, subject)
            check_against_tables(spec, subject, df)
            ok = df[valid_trials(df)]
            g = ok.groupby("session_id")[NLL_COL].agg(["mean", "size"]).reset_index()
            g["subject"], g["model_id"] = subject, model_id
            per_model.append(g)
    long = pd.concat(per_model, ignore_index=True)
    wide = long.pivot_table(index=["subject", "session_id"], columns="model_id", values="mean").reindex(columns=MODEL_IDS)
    n = long.pivot_table(index=["subject", "session_id"], columns="model_id", values="size")
    if not n.nunique(axis=1).le(1).all():
        print("warning: evaluated-trial counts differ between models in some sessions", flush=True)
    wide["n_trials"] = n.max(axis=1)
    wide = wide.reset_index()
    wide["date"] = wide.session_id.str.split("_").str[-2:].str.join("_")
    wide = wide.sort_values(["subject", "date"]).reset_index(drop=True)
    wide["best_model"] = wide[MODEL_IDS].idxmin(axis=1)
    return wide


def simple_heatmap(t: pd.DataFrame) -> Path:
    """Plain version: colors only (warm scale), sessions as contiguous rows, mouse names on the left."""
    v = t[MODEL_IDS].to_numpy(float)
    norm = Normalize(vmin=np.floor(np.nanmin(v) * 20) / 20, vmax=np.ceil(np.nanmax(v) * 20) / 20)
    cell_w, cell_h = 0.45, 0.075
    map_w, map_h = len(MODEL_IDS) * cell_w, len(t) * cell_h
    left, right, top, bottom = 1.0, 3.6, 3.6, 0.3
    fig_w, fig_h = left + map_w + right, top + map_h + bottom
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([left / fig_w, bottom / fig_h, map_w / fig_w, map_h / fig_h])
    ax.imshow(v, cmap=WARM, norm=norm, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(MODEL_IDS)), [MODEL_BY_ID[m].short_label for m in MODEL_IDS], fontsize=8, rotation=40,
                  ha="left", rotation_mode="anchor")
    ax.xaxis.tick_top()
    ax.set_yticks([])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for subject in SUBJECTS:
        rows = np.flatnonzero(t.subject.to_numpy() == subject)
        a, b = rows.min() - .5, rows.max() + .5
        ax.plot([-.75, -.75], [a + .3, b - .3], color="0.25", lw=1.2, clip_on=False)
        ax.text(-1.0, (a + b) / 2, subject, rotation=90, ha="center", va="center", fontsize=11, fontweight="bold")
    cax = fig.add_axes([(left + map_w + 0.35) / fig_w, bottom / fig_h + 0.15 * map_h / fig_h, 0.15 / fig_w, 0.7 * map_h / fig_h])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=WARM), cax=cax)
    cb.set_label("Mean NLL per trial (nats) — lower is better", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    fig.suptitle(f"Per-session NLL, held-out test sessions ({len(t)} sessions × {len(MODEL_IDS)} models)",
                 fontsize=11, fontweight="bold", x=(left + map_w / 2) / fig_w, y=1 - 0.2 / fig_h, va="top")
    pdf = OUT_DIR / "all_models_session_nll_heatmap_simple.pdf"
    fig.savefig(pdf)
    fig.savefig(pdf.with_suffix(".png"), dpi=200)
    plt.close(fig)
    return pdf


K5_ORDER = (ROOT / "results_post_analysis" / "expanded_model_comparison" / "pooled" / "clustering"
            / "sliding_window_pattern_exploration_zero_anchored_colstd_rowl2_ward_four_features_star"
            / "05_cluster_tables" / "session_heatmap_order.csv")
# the four models whose contrasts define the K5 clustering
CLUSTER_MODELS = ["m0_sensory", "m1_action_kernel", "m1_stimulus_kernel", "m2_dynamic"]
CLUSTER_COLORS = ["#4477AA", "#EE6677", "#228833", "#AA3377", "#CCBB44"]  # as in the K5 report
MOUSE_COLORS = {"MC06": "#52677e", "MC07": "#bf8f66", "MC08": "#819c91"}  # as in the K5 report


def simple_heatmap_k5(t: pd.DataFrame, model_ids=None, labels=None, suffix="") -> Path:
    """Simple heatmap with rows in exactly the K5 session-heatmap order (clusters C1..C5, Ward leaf order within)."""
    model_ids = list(model_ids or MODEL_IDS)
    labels = labels or [MODEL_BY_ID[m].short_label for m in model_ids]
    order = pd.read_csv(K5_ORDER)
    order = order[order.K.eq(5)].sort_values("row")
    t = order[["session_id", "cluster_label"]].merge(t, on="session_id", how="left", validate="one_to_one")
    if t[model_ids].isna().any().any() or len(t) != len(order):
        raise ValueError("K5 order and NLL table do not cover the same sessions")
    v = t[model_ids].to_numpy(float)
    norm = Normalize(vmin=np.floor(np.nanmin(v) * 20) / 20, vmax=np.ceil(np.nanmax(v) * 20) / 20)
    cell_w, cell_h = (0.45 if len(model_ids) > 6 else 1.25), 0.075
    map_w, map_h = len(model_ids) * cell_w, len(t) * cell_h
    left, right, top, bottom = 1.4, 3.6, (3.6 if len(model_ids) > 6 else 1.5), 0.6
    fig_w, fig_h = left + map_w + right, top + map_h + bottom
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([left / fig_w, bottom / fig_h, map_w / fig_w, map_h / fig_h])
    ax.imshow(v, cmap=WARM, norm=norm, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(model_ids)), labels, fontsize=8, rotation=40 if len(model_ids) > 6 else 0,
                  ha="left" if len(model_ids) > 6 else "center", rotation_mode="anchor")
    ax.xaxis.tick_top()
    ax.set_yticks([])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    labels = t.cluster_label.to_numpy()
    for c in range(1, 6):
        rows = np.flatnonzero(labels == c)
        a, b = rows.min() - .5, rows.max() + .5
        ax.add_patch(Rectangle((-.5 - 0.55 * 0.45 / cell_w, a), 0.3 * 0.45 / cell_w, b - a, color=CLUSTER_COLORS[c - 1], clip_on=False, lw=0))
        ax.text(-.5 - 0.75 * 0.45 / cell_w, (a + b) / 2, f"C{c}\nn = {len(rows)}", ha="right", va="center", fontsize=9, fontweight="bold",
                color=CLUSTER_COLORS[c - 1])
        if c > 1:
            ax.axhline(a, color="white", lw=1.5)
    for i, subject in enumerate(t.subject):  # mouse strip on the right, as in the K5 figure
        ax.add_patch(Rectangle((len(model_ids) - .5 + .2 * 0.45 / cell_w, i - .5), 0.35 * 0.45 / cell_w, 1, color=MOUSE_COLORS[subject], clip_on=False, lw=0))
    ax.text(len(model_ids) - .5 + .375 * 0.45 / cell_w, -1.0, "Mouse", ha="center", va="bottom", fontsize=8)
    ax.set_xlim(-.5, len(model_ids) - .5)
    ax.set_ylim(len(t) - .5, -.5)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor=c, label=m) for m, c in MOUSE_COLORS.items()], loc="lower center", ncol=3,
               frameon=False, fontsize=8, bbox_to_anchor=((left + map_w / 2) / fig_w, 0.05 / fig_h))
    cax = fig.add_axes([(left + map_w + 0.6) / fig_w, bottom / fig_h + 0.15 * map_h / fig_h, 0.15 / fig_w, 0.7 * map_h / fig_h])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=WARM), cax=cax)
    cb.set_label("Mean NLL per trial (nats) — lower is better", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    fig.suptitle(f"Per-session NLL, held-out test sessions ({len(t)} sessions × {len(model_ids)} models)\n"
                 "rows in the K5 cluster order (zero-anchored Ward, four features)",
                 fontsize=11, fontweight="bold", x=(left + map_w / 2) / fig_w, y=1 - 0.2 / fig_h, va="top")
    pdf = OUT_DIR / f"all_models_session_nll_heatmap_simple_K5_order{suffix}.pdf"
    fig.savefig(pdf)
    fig.savefig(pdf.with_suffix(".png"), dpi=200)
    plt.close(fig)
    return pdf


def main() -> None:
    t = session_table()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT_DIR / "all_models_session_nll.csv", index=False)

    # rows with a one-row gap between mice
    y, labels, seps, y0 = [], [], [], 0
    for subject in SUBJECTS:
        sub = t.index[t.subject == subject]
        seps.append((subject, y0, y0 + len(sub) - 1))
        for i in sub:
            y.append(y0)
            d = t.date[i]
            labels.append(f"{d[:4]}-{d[4:6]}-{d[6:8]} {d[9:11]}:{d[11:13]}")
            y0 += 1
        y0 += 1
    y = np.array(y)
    n_rows, n_cols = y0 - 1, len(MODEL_IDS)
    v = t[MODEL_IDS].to_numpy(float)
    norm = Normalize(vmin=np.floor(np.nanmin(v) * 20) / 20, vmax=np.ceil(np.nanmax(v) * 20) / 20)

    cell_w, cell_h = 0.72, 0.21
    map_w, map_h = n_cols * cell_w, n_rows * cell_h
    left, right, top, bottom = 1.9, 4.2, 4.3, 1.2
    fig_w, fig_h = left + map_w + right, top + map_h + bottom
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([left / fig_w, bottom / fig_h, map_w / fig_w, map_h / fig_h])

    grid = np.full((n_rows, n_cols), np.nan)
    grid[y] = v
    ax.imshow(np.ma.masked_invalid(grid), cmap=CMAP, norm=norm, aspect="auto", interpolation="nearest")
    best = np.nanargmin(v, axis=1)
    for r, row_v, b in zip(y, v, best):
        for j, val in enumerate(row_v):
            if np.isfinite(val):
                ax.text(j, r, f"{val:.3f}", ha="center", va="center", fontsize=6.3,
                        color="white" if norm(val) > 0.55 else "#1a1a1a", fontweight="bold" if j == b else "normal")
        ax.add_patch(Rectangle((b - .5, r - .5), 1, 1, fill=False, ec="#d62728", lw=1.3))
    for r, n in zip(y, t.n_trials):
        ax.text(n_cols - .4, r, f"{int(n)}", ha="left", va="center", fontsize=6.3, color="0.35")
    ax.text(n_cols - .4, -1.0, "trials", ha="left", va="center", fontsize=7, color="0.35")
    for subject, a, b in seps:
        ax.text(-2.45, (a + b) / 2, subject, rotation=90, ha="center", va="center", fontsize=12, fontweight="bold")
        ax.plot([-2.2, -2.2], [a - .4, b + .4], color="0.3", lw=1.2, clip_on=False)
    ax.set_yticks(y, labels, fontsize=6.5)
    ax.set_xticks(range(n_cols), [MODEL_BY_ID[m].short_label for m in MODEL_IDS], fontsize=7.5, rotation=40, ha="left",
                  rotation_mode="anchor")
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)

    # footer: sessions won and mean of session NLLs per model, per mouse and overall
    wins = t.best_model.value_counts().reindex(MODEL_IDS).fillna(0).astype(int)
    foot = [("sessions won", [str(w) for w in wins]), ("mean NLL", [f"{t[m].mean():.3f}" for m in MODEL_IDS])]
    for k, (name, vals) in enumerate(foot):
        yy = n_rows + 0.9 + k * 1.2
        ax.text(-0.6, yy, name, ha="right", va="center", fontsize=8, fontweight="bold", clip_on=False)
        for j, s in enumerate(vals):
            ax.text(j, yy, s, ha="center", va="center", fontsize=7.5, fontweight="bold" if j == int(np.argmax(wins)) or
                    (k == 1 and j == int(np.argmin(t[MODEL_IDS].mean()))) else "normal", clip_on=False)
    ax.set_ylim(n_rows - .5, -.5)

    cax = fig.add_axes([(left + map_w + 0.9) / fig_w, 0.3, 0.18 / fig_w, 0.4])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax)
    cb.set_label("Mean NLL per trial (nats) — lower is better", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    per_mouse = t.groupby("subject").best_model.value_counts().unstack(fill_value=0).reindex(columns=MODEL_IDS, fill_value=0)
    lead = MODEL_BY_ID[wins.idxmax()].short_label
    fig.suptitle(f"Per-session NLL on held-out test sessions — all {n_cols} models, {len(t)} sessions\n"
                 f"red outline / bold = best model in that session; most sessions won: {lead} ({wins.max()}/{len(t)})",
                 fontsize=12, fontweight="bold", x=(left + map_w / 2) / fig_w, y=1 - 0.25 / fig_h, va="top")
    pdf = OUT_DIR / "all_models_session_nll_heatmap.pdf"
    fig.savefig(pdf)
    fig.savefig(pdf.with_suffix(".png"), dpi=130)
    plt.close(fig)
    print("wrote", pdf, flush=True)
    print(per_mouse.rename(columns=lambda m: MODEL_BY_ID[m].short_label).T.to_string())
    print("wrote", simple_heatmap(t), flush=True)
    print("wrote", simple_heatmap_k5(t), flush=True)
    print("wrote", simple_heatmap_k5(t, CLUSTER_MODELS, ["Sensory", "Sensory +\naction history", "Sensory +\nWSLS history",
                                                         "Sensory +\ndynamic block length"], "_four_clustering_models"), flush=True)
    print(t[MODEL_IDS].mean().rename(lambda m: MODEL_BY_ID[m].short_label).round(4).to_string())


if __name__ == "__main__":
    main()
