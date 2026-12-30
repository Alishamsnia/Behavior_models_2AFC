#!/usr/bin/env python3
"""Pooled Figure 25 for 20 models x 4 mice (MC06, MC07, MC08, YH24LG; 128
held-out sessions).

The pages, statistics and output names are exactly those of
extra_tools/fig25_pooled.py (and the shared functions in
post_analysis/expanded_model_comparison/block_bootstrap_figures.py); nothing in
those files or in config.py is edited. This driver only:

* supplies its own 20-model registry (the 13 frozen config.py specs plus the
  no-sensory block-switch priors and the five M5 joint models) and points the
  two plotting modules at it in-process;
* reads each window's held-out score directly from the window's own
  split_and_session_metrics.csv (test, ALL_SESSIONS). For the 13 configured
  models on MC06/MC07/MC08 this reproduces the collected
  sliding_window_metrics.csv tables exactly; test rank = window id + 12
  (9 train + 3 validation sessions precede each test session);
* adds a fourth mouse style for the chronology panels.

Windows installed by forced_best_train_nll.py are included, as in the previous
pooled figure. No model is retrained.

  python extra_tools/fig25_pooled_20models.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT / "extra_tools"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from post_analysis.expanded_model_comparison import block_bootstrap_figures as bbf  # noqa: E402
from post_analysis.expanded_model_comparison.config import (  # noqa: E402
    MODEL_BY_ID as CONFIG_MODEL_BY_ID,
    WORKFLOW_DIRECTORY,
    ExpandedModelSpec,
)
from post_analysis.common import RESULTS_SLIDING_ROOT  # noqa: E402
import fig25_pooled  # noqa: E402

MICE = ("MC06", "MC07", "MC08", "YH24LG")
EXPECTED_WINDOWS = {"MC06": 32, "MC07": 30, "MC08": 30, "YH24LG": 36}
TEST_RANK_OFFSET = 12  # 9 training + 3 validation sessions before each test session

# Two new colour groups; the 13 existing group colours are unchanged.
NEW_GROUP_COLOR = {
    "block_switch_prior": "#332288",  # no-sensory learnRatio block-switch priors
    "m5_joint": "#8C564B",            # M5 joint-history models
}


def _new(model_id, directory, label, group):
    return ExpandedModelSpec(model_id, directory, label, label, group, group, (), NEW_GROUP_COLOR[group])


def _old(model_id):
    return CONFIG_MODEL_BY_ID[model_id]


# Order follows the user's grouping: priors, sensory, sensory + priors,
# joint priors, sensory + joint priors.
MODEL_SPECS = (
    _old("pure_wsls"),
    _old("pure_action"),
    _old("extended_wsls"),
    _old("extended_action"),
    _new("pure_static", "Pure_static_block_length_v1", "learnRatio_learnStaticBlockSwitch_lapse", "block_switch_prior"),
    _new("pure_dynamic", "Pure_dynamic_block_length_v1", "learnRatio_learnDynamicBlockSwitch_lapse", "block_switch_prior"),
    _old("m0_sensory"),
    _old("m1_previous_wsls_bias"),
    _old("m1_previous_action_bias"),
    _old("m1_stimulus_kernel"),
    _old("m1_action_kernel"),
    _old("m2_static"),
    _old("m2_dynamic"),
    _old("m2_dynamic_wsls_bias"),
    _old("m2_dynamic_repetition_bias"),
    _new("m5_pure_joint_dynamic_wslsHist_action_hist", "M5_pure_joint_dynamic_wslsHist_action_hist",
         "actionHistory_wslsHistory_learnRatio_learnDynamicBlockSwitch", "m5_joint"),
    _new("m5_joint_dynamic_wslsHist_action_hist", "M5_joint_dynamic_wslsHist_action_hist",
         "sensory_(actionHistory_wslsHistory_learnRatio_learnDynamicBlockSwitch)_lapse", "m5_joint"),
    _new("m5_joint_wslsHist_action_hist", "M5_joint_wslsHist_action_hist",
         "sensory_(actionHistory_wslsHistory)_lapse", "m5_joint"),
    _new("m5_joint_dynamic_action_hist", "M5_joint_dynamic_action_hist",
         "sensory_(actionHistory_learnRatio_learnDynamicBlockSwitch)_lapse", "m5_joint"),
    _new("m5_joint_dynamic_wslsHist", "M5_joint_dynamic_wslsHist",
         "sensory_(wslsHistory_learnRatio_learnDynamicBlockSwitch)_lapse", "m5_joint"),
)
MODEL_BY_ID = {spec.model_id: spec for spec in MODEL_SPECS}
MODEL_ORDER = tuple(spec.model_id for spec in MODEL_SPECS)
if len(MODEL_ORDER) != 20 or len(set(MODEL_ORDER)) != 20:
    raise RuntimeError("expected 20 distinct models")

MOUSE_STYLES = fig25_pooled.MOUSE_STYLES + ({"color": "#555555", "marker": "D", "linestyle": "-."},)


def _window_test_row(window_dir: Path) -> pd.Series:
    manifest = json.loads((window_dir / "window_manifest.json").read_text(encoding="utf-8"))
    forced = (window_dir / "NOT_STANDARD_WINDOW_forced_best_training_nll.txt").is_file()
    if manifest.get("status") != "complete" and not forced:
        raise ValueError(f"{window_dir}: not complete (status={manifest.get('status')!r})")
    metrics = pd.read_csv(window_dir / "split_and_session_metrics.csv")
    row = metrics[metrics["split_role"].eq("test") & metrics["session_id"].eq("ALL_SESSIONS")]
    if len(row) != 1:
        raise ValueError(f"{window_dir}: expected one pooled test row, found {len(row)}")
    return row.iloc[0]


def load_mouse(mouse: str) -> bbf.LoadedScores:
    nll: dict[str, dict[int, float]] = {}
    counts: dict[int, set[int]] = {}
    for spec in MODEL_SPECS:
        root = RESULTS_SLIDING_ROOT / spec.directory / mouse / WORKFLOW_DIRECTORY
        windows = sorted(root.glob("window_*"))
        if len(windows) != EXPECTED_WINDOWS[mouse]:
            raise ValueError(f"{spec.model_id} {mouse}: {len(windows)} windows, expected {EXPECTED_WINDOWS[mouse]}")
        nll[spec.model_id] = {}
        for window_dir in windows:
            window_id = int(re.match(r"window_(\d+)_", window_dir.name).group(1))
            row = _window_test_row(window_dir)
            nll[spec.model_id][window_id] = float(row["mean_nll"])
            counts.setdefault(window_id, set()).add(int(row["valid_trial_count"]))
    wide = pd.DataFrame(nll).reindex(columns=list(MODEL_ORDER)).sort_index()
    expected_ids = list(range(1, EXPECTED_WINDOWS[mouse] + 1))
    if wide.index.tolist() != expected_ids:
        raise ValueError(f"{mouse}: window ids {wide.index.tolist()} are not 1..{len(expected_ids)}")
    if wide.isna().any().any() or not np.isfinite(wide.to_numpy()).all():
        raise ValueError(f"{mouse}: incomplete or non-finite score matrix")
    if any(len(counts[w]) != 1 for w in expected_ids):
        raise ValueError(f"{mouse}: valid trial counts differ across models within a window")
    return bbf.LoadedScores(
        matrix=wide.to_numpy(dtype=float),
        model_ids=MODEL_ORDER,
        test_ranks=np.asarray(expected_ids, dtype=int) + TEST_RANK_OFFSET,
        trial_counts=np.asarray([next(iter(counts[w])) for w in expected_ids], dtype=int),
    )


def load_pooled_scores(mice):
    per_mouse = {mouse: load_mouse(mouse) for mouse in mice}
    pooled = bbf.LoadedScores(
        matrix=np.vstack([s.matrix for s in per_mouse.values()]),
        model_ids=MODEL_ORDER,
        test_ranks=np.concatenate([s.test_ranks for s in per_mouse.values()]),
        trial_counts=np.concatenate([s.trial_counts for s in per_mouse.values()]),
        strata=tuple(len(s.matrix) for s in per_mouse.values()),
    )
    if len(pooled.matrix) != 128:
        raise ValueError(f"expected 128 held-out sessions, got {len(pooled.matrix)}")
    return pooled, per_mouse


def _document_page_20(pooled, per_mouse, replicates, primary_length):
    """fig25_pooled._document_page with only the grid proportions changed
    (taller panel A so 20 two-line labels fit; slightly wider left column).
    Panels, statistics and all text are the original functions'."""
    import matplotlib.pyplot as plt

    fp = fig25_pooled
    n_models = len(pooled.model_ids)
    n_pairs = n_models * (n_models - 1) // 2
    primary_results, _ = bbf._document_pair_results(
        pooled.matrix, pooled.model_ids, primary_length, replicates, pooled.strata,
    )
    figure = plt.figure(figsize=(16.54, 11.69), layout="constrained")
    # Left column in its own sub-grid so the matrix's tall vertical x labels
    # do not enlarge the margins of the left-hand rows.
    outer = figure.add_gridspec(2, 2, width_ratios=(1.0, 1.2), height_ratios=(1.0, 0.045))
    left = outer[0, 0].subgridspec(4, 1, height_ratios=LEFT_HEIGHT_RATIOS)

    class _Grid:  # maps the original grid[...] indices onto outer/left
        def __getitem__(self, key):
            rows, col = key
            if rows == 4:
                return outer[1, :]
            if col == 1:
                return outer[0, 1]
            return left[rows, 0]

    grid = _Grid()
    ranking_ax = figure.add_subplot(grid[0, 0])
    leader, runner_up = fp._ranking_panel(ranking_ax, pooled, per_mouse)
    top_two = bbf._oriented_result(bbf._result_lookup(primary_results), leader, runner_up)
    verdict = "superiority supported" if top_two.holm_p < 0.05 else "superiority not established"
    ranking_ax.text(
        0.99, 0.96, f"Top two: Holm p={top_two.holm_p:.3g} (raw p={top_two.raw_p:.3g}); {verdict}",
        transform=ranking_ax.transAxes, ha="right", va="top", fontsize=6.3,
    )
    bbf._pair_matrix_panel(
        figure.add_subplot(grid[:4, 1]), pooled.model_ids, primary_results,
        f"B  Guide method: all {n_pairs} paired comparisons", label_fontsize=4.0,
    )
    trajectory_ax = figure.add_subplot(grid[1, 0])
    fp._trajectory_panel(trajectory_ax, per_mouse, leader, runner_up)
    trajectory_ax.set_xlabel("Chronological test rank within each mouse", fontsize=8)
    fp._acf_panel(figure.add_subplot(grid[2, 0]), per_mouse, leader, runner_up)
    bbf._document_sensitivity_panel(figure.add_subplot(grid[3, 0]), pooled, leader, runner_up, replicates)
    footer_ax = figure.add_subplot(grid[4, :])
    footer_ax.axis("off")
    footer_ax.text(
        0.5, 0.5,
        f"{fp._session_text(per_mouse)}; {n_models} models; B={replicates:,}; primary L={primary_length}; "
        f"equal-session weighting; moving blocks drawn within each mouse (never across mice); "
        f"pointwise percentile 95% CIs; uncentred 2x-min tails; Holm family={n_pairs}.\n"
        "Edge shift = exact expected bootstrap effect minus observed effect. Inference is conditional on these mice "
        "(between-mouse variability is not resampled); no model was retrained.",
        ha="center", va="center", fontsize=7.2, wrap=True,
    )
    figure.suptitle(fp._title(tuple(per_mouse), n_models) + " - paired moving-block bootstrap (guide)",
                    fontsize=12, fontweight="bold")
    return figure, primary_results


def _layout_fixes() -> None:
    """Presentation only (the longer 20-model labels): give ranking panel A one
    empty row of headroom for the 'Top two' note and move its legend to the
    empty lower-left corner; break the long reference-model panel titles on
    page 2 onto a second line so they stay on the page."""

    ranking = fig25_pooled._ranking_panel

    def ranking_panel(ax, pooled, per_mouse):
        result = ranking(ax, pooled, per_mouse)
        n = len(pooled.model_ids)
        ax.set_ylim(n - 0.5, -2.0)
        ax.set_yticks(ax.get_yticks(), [bbf._model_label(pooled.model_ids[i], LABEL_WRAP)
                                        for i in np.argsort(pooled.matrix.mean(axis=0))],
                      fontsize=5.6, linespacing=1.0)
        legend = ax.get_legend()
        handles, labels = legend.legend_handles, [t.get_text() for t in legend.get_texts()]
        ax.legend(handles=handles, labels=labels, fontsize=6, loc="lower left",
                  frameon=True, framealpha=0.9, edgecolor="none")
        return result

    fig25_pooled._ranking_panel = ranking_panel

    trajectory = fig25_pooled._trajectory_panel

    def trajectory_panel(ax, per_mouse, leader, runner_up):
        trajectory(ax, per_mouse, leader, runner_up)
        # 4 mice in one row overhang the axes and steal width from the column
        ax.legend(fontsize=6, ncol=2, frameon=False, loc="upper left")

    fig25_pooled._trajectory_panel = trajectory_panel

    def wrap_title(function):
        def wrapped(ax, *args, **kwargs):
            output = function(ax, *args, **kwargs)
            title = ax.get_title(loc="left")
            if " vs " in title:
                head, tail = title.split(" vs ", 1)
                lines, current = [], ""
                for part in tail.split("_"):  # wrap at underscores, ~55 chars per line
                    candidate = f"{current}_{part}" if current else part
                    if len(candidate) > 55 and current:
                        lines.append(current + "_")
                        current = part
                    else:
                        current = candidate
                lines.append(current)
                ax.set_title(head + " vs\n" + "\n".join(lines), loc="left", fontweight="bold", fontsize=9)
            return output
        return wrapped

    bbf._reference_forest_panel = wrap_title(bbf._reference_forest_panel)
    bbf._equivalence_panel = wrap_title(bbf._equivalence_panel)

    pair_matrix = bbf._pair_matrix_panel

    def pair_matrix_panel(ax, model_ids, results, title, label_fontsize=4.6):
        output = pair_matrix(ax, model_ids, results, title, label_fontsize)
        # 55-degree, 3-line labels collide at 20 models; use vertical 2-line labels
        labels = [bbf._model_label(model_id, LABEL_WRAP) for model_id in model_ids]
        ax.set_xticks(np.arange(len(model_ids)), labels, fontsize=6.3)
        ax.set_yticks(np.arange(len(model_ids)), labels, fontsize=6.3)
        for tick in ax.get_xticklabels():
            tick.set_rotation(90)
            tick.set_ha("center")
            tick.set_va("top")
            tick.set_linespacing(1.0)
        for tick in ax.get_yticklabels():
            tick.set_linespacing(1.0)
        # The footnote is an off-axes text at a fixed axes fraction; with taller
        # vertical labels it would collide, and its long single line made the
        # constrained layout shrink the matrix. Show it as the x-axis label
        # (same text, two lines), which the layout places below the ticks.
        for text in list(ax.texts):
            content = text.get_text()
            if content.startswith("Upper triangle only."):
                text.remove()
                ax.set_xlabel(content.replace(" Positive favors", "\nPositive favors", 1),
                              fontsize=6.8, labelpad=6)
        return output

    bbf._pair_matrix_panel = pair_matrix_panel

    def checked(page_function, name):
        def wrapped(*args, **kwargs):
            output = page_function(*args, **kwargs)
            figure = output[0]
            figure.canvas.draw()
            problems = {}
            for index, ax in enumerate(figure.axes):
                for axis in ("x", "y"):
                    labels = ax.get_xticklabels() if axis == "x" else ax.get_yticklabels()
                    hits = _overlaps(labels, figure)
                    if hits:
                        problems[f"axes {index} ({ax.get_title(loc='left')[:30]!r}) {axis} ticks"] = hits[:3]
                # every in-panel text (cell values, annotations, notes) against
                # each other and against this panel's tick labels
                hits = _overlaps(list(ax.texts) + ax.get_yticklabels(), figure)
                hits += _overlaps(list(ax.texts) + ax.get_xticklabels(), figure)
                legend = ax.get_legend()
                if legend is not None:
                    hits += _overlaps(list(legend.get_texts()) + list(ax.texts), figure)
                if hits:
                    problems[f"axes {index} ({ax.get_title(loc='left')[:30]!r}) texts"] = sorted(set(hits))[:3]
            if problems:
                raise RuntimeError(f"{name}: tick-label overlaps remain: {problems}")
            print(f"{name}: tick-label overlap check passed", flush=True)
            return output
        return wrapped

    fig25_pooled._document_page = checked(_document_page_20, "page 1")
    fig25_pooled._hybrid_page = checked(fig25_pooled._hybrid_page, "page 2")


def _install() -> None:
    """Point the unchanged plotting modules at the 20-model registry."""
    for module in (bbf, fig25_pooled):
        module.MODEL_BY_ID = MODEL_BY_ID
        module.MODEL_ORDER = MODEL_ORDER
    fig25_pooled.MOUSE_STYLES = MOUSE_STYLES
    fig25_pooled.load_pooled_scores = load_pooled_scores
    _layout_fixes()


GRANT_GROUP_NAMES = {
    "block_switch_prior": "Learned block inference only (no sensory)",
    "m5_joint": "Joint history / block-inference priors",
}


def _install_grant():
    """Point the unchanged grant-panel script (extra_tools/fig25_pooled_grant.py)
    at the same 20-model registry, loader and colours."""
    import fig25_pooled_grant as grant

    grant.MODEL_BY_ID = MODEL_BY_ID
    grant.GROUP_COLOR = {**grant.GROUP_COLOR, **NEW_GROUP_COLOR}
    grant.GROUP_NAMES = {**grant.GROUP_NAMES, **GRANT_GROUP_NAMES}
    grant.load_pooled_scores = load_pooled_scores
    return grant


LABEL_WRAP = 42  # characters per tick-label line, broken only at underscores
# Page-1 left column: ranking A, trajectory, ACF, sensitivity.
LEFT_HEIGHT_RATIOS = (1.6, 0.62, 0.40, 0.62)


def _overlaps(texts, figure) -> list[tuple[str, str]]:
    """Pairs of visible text artists whose rendered boxes intersect."""
    renderer = figure.canvas.get_renderer()
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in texts if t.get_visible() and t.get_text()]
    hits = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]):
                hits.append((boxes[i][0], boxes[j][0]))
    return hits


def _grant_generate(grant, mice, replicates):
    """Same content as fig25_pooled_grant.generate (panels, numbers, legend
    text), with a page geometry sized for 20 models so no tick label or cell
    text collides. Fails if any overlap remains."""
    from matplotlib.colors import SymLogNorm
    import matplotlib.pyplot as plt

    pooled, per_mouse = load_pooled_scores(mice)
    length = bbf.DEFAULT_PRIMARY_LENGTH
    results, _ = bbf._document_pair_results(pooled.matrix, pooled.model_ids, length, replicates, pooled.strata)
    lookup = bbf._result_lookup(results)
    n = len(pooled.model_ids)
    n_pairs = n * (n - 1) // 2
    n_sessions = len(pooled.matrix)
    session_parts = ", ".join(f"{mouse} {len(s.matrix)}" for mouse, s in per_mouse.items())
    label = lambda model_id: bbf._model_label(model_id, LABEL_WRAP)  # noqa: E731

    style = {"font.family": "Liberation Sans", "pdf.fonttype": 42, "axes.spines.top": False,
             "axes.spines.right": False, "axes.linewidth": 0.6}
    with plt.rc_context(style):
        W, H = 11.0, 8.5
        figure = plt.figure(figsize=(W, H))
        side = 4.1  # inches; both panels are squares
        top = 0.93
        ranking_ax = figure.add_axes((1.75 / W, top - side / H, 2.55 / W, side / H))
        matrix_ax = figure.add_axes((5.75 / W, top - side / H, side / W, side / H))
        colorbar_ax = figure.add_axes((10.0 / W, top - side / H + 0.15 * side / H, 0.008, 0.7 * side / H))

        # Panel A (grant._ranking_panel with wider wrap and room for it)
        means = pooled.matrix.mean(axis=0)
        order = np.argsort(means)
        y = np.arange(n)
        for yi, index in zip(y, order):
            ranking_ax.scatter(means[index], yi, s=18, color=MODEL_BY_ID[pooled.model_ids[index]].color,
                               zorder=3, linewidths=0)
        ranking_ax.set_yticks(y, [label(pooled.model_ids[i]) for i in order], fontsize=5.2, linespacing=1.0)
        ranking_ax.set_ylim(n - 0.5, -0.5)
        ranking_ax.grid(axis="y", **grant.GRID)
        ranking_ax.grid(axis="x", visible=False)
        ranking_ax.set_axisbelow(True)
        ranking_ax.tick_params(axis="x", labelsize=6.5)
        ranking_ax.tick_params(axis="y", length=0)
        ranking_ax.set_xlabel("Mean held-out NLL (nats/choice; lower is better)", fontsize=7)
        ranking_ax.set_title("A  Held-out ranking (pooled)", loc="left", fontweight="bold", fontsize=8.5)
        leader, runner_up = pooled.model_ids[order[0]], pooled.model_ids[order[1]]
        top_two = bbf._oriented_result(lookup, leader, runner_up)

        # Panel B (grant._matrix_panel, vertical x labels, cell text 3.3 pt)
        values = np.full((n, n), np.nan)
        for r in range(n):
            for c in range(r + 1, n):
                values[r, c] = bbf._oriented_result(lookup, pooled.model_ids[r], pooled.model_ids[c]).observed
        display = 1_000 * values
        maximum = max(float(np.nanmax(np.abs(display))), 0.01)
        image = matrix_ax.imshow(display, cmap="RdBu", norm=SymLogNorm(linthresh=2.0, vmin=-maximum, vmax=maximum),
                                 interpolation="nearest", aspect="equal")
        cell_texts = []
        for r in range(n):
            for c in range(r + 1, n):
                result = bbf._oriented_result(lookup, pooled.model_ids[r], pooled.model_ids[c])
                star = "*" if result.holm_p < 0.05 else ""
                cell_texts.append(matrix_ax.text(
                    c, r, f"{1000 * result.observed:+.1f}{star}\n{bbf._format_p_short(result.raw_p)}",
                    ha="center", va="center", fontsize=3.3, linespacing=1.0,
                    color="white" if abs(result.observed) > 0.025 else "black"))
        labels = [label(m) for m in pooled.model_ids]
        matrix_ax.set_xticks(np.arange(n), labels, rotation=90, ha="center", va="top", fontsize=4.6, linespacing=1.0)
        matrix_ax.set_yticks(np.arange(n), labels, fontsize=4.6, linespacing=1.0)
        matrix_ax.tick_params(length=0)
        matrix_ax.grid(False)
        for spine in matrix_ax.spines.values():
            spine.set_visible(False)
        matrix_ax.set_xlim(-0.5, n - 0.5)
        matrix_ax.set_ylim(n - 0.5, -0.5)
        matrix_ax.set_title("B  All pairwise comparisons (pooled)", loc="left", fontweight="bold", fontsize=8.5)
        colorbar = figure.colorbar(image, cax=colorbar_ax)
        colorbar.set_label(r"Row advantage $\times$1,000 (nats/choice)", fontsize=6.2)
        colorbar.ax.tick_params(labelsize=5.5, width=0.5, length=2)
        colorbar.outline.set_linewidth(0.4)

        legend_top = 0.255
        group_handles = [
            plt.Line2D([], [], marker="o", linestyle="", markersize=4.4, markeredgewidth=0,
                       color=grant.GROUP_COLOR[group], label=name)
            for group, name in grant.GROUP_NAMES.items()
            if any(MODEL_BY_ID[model].group == group for model in pooled.model_ids)
        ]
        groups = figure.legend(handles=group_handles, title="Model class (marker color)", loc="upper left",
                               bbox_to_anchor=(0.02, legend_top), fontsize=6.3, title_fontsize=6.9,
                               frameon=True, edgecolor="#cccccc", alignment="left", handletextpad=0.3)
        groups.get_title().set_fontweight("bold")
        grant._text_legend(figure, [
            f"Mice: {len(per_mouse)} ({', '.join(per_mouse)})",
            f"Held-out test sessions: {n_sessions} ({session_parts})",
            "One sliding window per test session (9 train / 3 validation / 1 test)",
            f"Models: {n}; marker = equal-session mean held-out NLL",
            f"Leader vs runner-up: {1000 * top_two.observed:.1f}" + r" $\times10^{-3}$ nats/choice",
            f"   95% CI [{1000 * top_two.ci95_low:.1f}, {1000 * top_two.ci95_high:.1f}]" + r" $\times10^{-3}$",
            f"   Holm p = {top_two.holm_p:.3g} (raw p = {top_two.raw_p:.2g}; family = {n_pairs})",
        ], "Data and top-two test", anchor=(0.30, legend_top))
        grant._text_legend(figure, [
            "Upper triangle; one cell per model pair",
            r"   top: row advantage = NLL(column) $-$ NLL(row), $\times$1,000; blue favors the row",
            "   bottom: raw two-sided bootstrap p (uncentred, 2x min tail)",
            f"   * Holm-adjusted p < 0.05 across all {n_pairs} pairs",
            f"Paired moving-block bootstrap: L = {length}, B = {replicates:,} resamples",
            "   blocks drawn within each mouse, never across mice",
            f"   {n_sessions} sessions equally weighted; percentile 95% CIs",
            "Inference conditional on these mice; exploratory",
        ], "Pairwise test (panel B)", anchor=(0.635, legend_top))

        figure.canvas.draw()
        checks = {
            "panel A y labels": _overlaps(ranking_ax.get_yticklabels(), figure),
            "panel B x labels": _overlaps(matrix_ax.get_xticklabels(), figure),
            "panel B y labels": _overlaps(matrix_ax.get_yticklabels(), figure),
            "panel B cell text": _overlaps(cell_texts, figure),
            "B y labels vs A": _overlaps(matrix_ax.get_yticklabels() + ranking_ax.get_xticklabels()
                                         + [ranking_ax.xaxis.label], figure),
        }
        renderer = figure.canvas.get_renderer()
        lowest_tick = min(t.get_window_extent(renderer).y0 for t in matrix_ax.get_xticklabels())
        legend_boxes = [a.get_window_extent(renderer) for a in figure.legends]
        if any(lowest_tick < box.y1 for box in legend_boxes):
            checks["panel B x labels vs legends"] = [("x labels", "legend")]
        page = figure.bbox
        outside = [t.get_text() for t in matrix_ax.get_xticklabels() + matrix_ax.get_yticklabels()
                   + ranking_ax.get_yticklabels() if not page.contains(*t.get_window_extent(renderer).p0)]
        if outside:
            checks["off page"] = outside
        problems = {k: v for k, v in checks.items() if v}
        if problems:
            plt.close(figure)
            raise RuntimeError(f"text overlaps remain: {problems}")
        print("overlap check: none (A y labels, B x/y labels, B cell text, labels vs legends, page bounds)")

        output = grant.OUTPUT_DIR / f"{grant.STEM}.pdf"
        figure.savefig(output, metadata={"Title": "Pooled held-out model comparison (Figure 25 A-B)"})
        figure.savefig(grant.OUTPUT_DIR / f"{grant.STEM}.png", dpi=300)
        plt.close(figure)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replicates", type=int, default=bbf.DEFAULT_REPLICATES)
    parser.add_argument("--only", choices=("both", "main", "grant"), default="both",
                        help="main = 2-page PDF + CSVs; grant = single-page panels A+B (PDF+PNG)")
    args = parser.parse_args()
    _install()
    if args.only in ("both", "main"):
        print(fig25_pooled.generate(MICE, args.replicates))
    if args.only in ("both", "grant"):
        print(_grant_generate(_install_grant(), MICE, args.replicates))


if __name__ == "__main__":
    main()
