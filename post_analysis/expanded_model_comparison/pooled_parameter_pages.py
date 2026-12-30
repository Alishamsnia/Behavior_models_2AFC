"""Fitted-parameter analysis for the 20 Figure-25 models, one PDF page per model.

Output (single file, no PNGs):
  results_post_analysis/expanded_model_comparison/pooled/parameters/model_parameters_20models.pdf
  results_post_analysis/expanded_model_comparison/pooled/parameters/model_parameters_20models_windows.csv

Models, order and page titles are exactly the 20-model registry of
extra_tools/fig25_pooled_20models.py (MC06, MC07, MC08, YH24LG; one fit per
sliding window). Each page has one row per fitted parameter (plus derived
rows, below) and three panels:

  1. mean +/- SEM across windows for each subject, then pooled
     (pooled = mean of the subject means +/- SEM across subjects);
  2. chronology: every window's value in window order per subject, with a
     LOWESS-smoothed trajectory per subject;
  3. pooled progression: for each subject, windows are placed on a 0-100 %
     course and averaged in bins of 20 % stepped by 10 % (9 bins); the
     subject bin means are then averaged across subjects (mean +/- SEM).

Values come from the winning start of each window (multistart winner's
best_constrained_parameters; M5 joint models: fit_result.json best_checkpoint
decoded with the model package's own decode(), cross-checked against
parameter_history.csv where that log holds the checkpoint). Logit parameters are shown on their probability scale
(a -> alpha, eta_logit -> eta, action/wsls_logit -> alpha), and the static
hazard logit ah -> hazard = sigmoid(ah). No model is refitted.

Derived rows:
  * sensory noise SD sigma(s) = sqrt(w s^2 + s0^2) at s = 0.5 s and 2.0 s
    (the model's own measurement SD, bayesian.py; ~ category means of all mice);
  * dynamic-hazard models: hazard curve h(r) = sigmoid(ah + bh (r - 23)),
    r = 1..65 -- panel 1 window-averaged mean curves, panel 2 per-subject
    sliding-bin curves light (early) -> dark (late), panel 3 the same pooled,
    dots where a curve crosses 0.5 -- and the median block duration (run length
    where survival reaches 0.5, constant h(65) tail beyond the cap).
M5 windows whose mixture weight for a component is 0 (<= 1e-12) are excluded
from that component's rows (alpha_*, or ah/delta0/bh/hazard/median duration);
they appear as hollow marks along the bottom of the chronology panel. Bin
positions always come from the complete window sequence. No grids.

Under the rows, each page adds a parameter co-variation section (parameter_covariation.py):
subject and pooled Spearman matrices of levels (upper) and window-to-window changes (lower), and
for up to four pairs the z-scored trajectories, the change-vs-change scatter and the share of steps
moving in the same / opposite direction, per subject and pooled. Written to
model_parameters_20models_pair_correlations.csv as well. Hollow = fit flagged not converged.

  python post_analysis/expanded_model_comparison/pooled_parameter_pages.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "extra_tools"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from statsmodels.nonparametric.smoothers_lowess import lowess  # noqa: E402

import fig25_pooled_20models as fig25  # noqa: E402
from post_analysis.expanded_model_comparison.config import (  # noqa: E402
    MODEL_BY_ID as CONFIG_MODEL_BY_ID, WORKFLOW_DIRECTORY,
)
from post_analysis.common import RESULTS_SLIDING_ROOT  # noqa: E402
from post_analysis.expanded_model_comparison import parameter_covariation as covariation  # noqa: E402

OUT = REPO / "results_post_analysis" / "expanded_model_comparison" / "pooled" / "parameters"
PDF_NAME = "model_parameters_20models.pdf"
CSV_NAME = "model_parameters_20models_windows.csv"
PAIRS_CSV_NAME = "model_parameters_20models_pair_correlations.csv"
MICE = fig25.MICE
# Okabe-Ito subset (validated: CVD dE >= 7.6 adjacent, so every subject also has its own marker)
STYLE = {
    "MC06": dict(color="#0072B2", marker="o"),
    "MC07": dict(color="#D55E00", marker="s"),
    "MC08": dict(color="#009E73", marker="^"),
    "YH24LG": dict(color="#CC79A7", marker="D"),
}
POOLED_COLOR = "#222222"
BIN_WIDTH, BIN_STEP = 0.20, 0.10
LOWESS_FRAC = 0.4
PAGE_WIDTH = 15  # inches

# Parameter orders for models outside config.py (from their src packages)
EXTRA_PARAMETER_NAMES = {
    "pure_static": ("ell_short", "ell_long", "ah", "delta0"),
    "pure_dynamic": ("ell_short", "ell_long", "ah", "delta0", "bh"),
}
STATIC_HAZARD_MODELS = {"pure_static", "m2_static"}  # ah is the constant hazard logit

DESCRIPTION = {
    "w": "w  (Weber noise coef.)",
    "s0": "s0  (baseline noise, s)",
    "ell_short": "ell_short  (lapse, short)",
    "ell_long": "ell_long  (lapse, long)",
    "kappa": "kappa  (cost ratio; 1 = unbiased)",
    "alpha": "alpha = sigmoid(a)  (history decay)",
    "eta": "eta = sigmoid(eta_logit)  (bias weight)",
    "hazard": "hazard = sigmoid(ah)",
    "ah": "ah  (hazard logit at centre)",
    "bh": "bh  (hazard slope / trial)",
    "delta0": "delta0  (prototype contrast)",
    "alpha_action": "alpha_action  (action-history decay)",
    "alpha_wsls": "alpha_wsls  (WSLS-history decay)",
    "weight_action": "weight_action  (mixture)",
    "weight_wsls": "weight_wsls  (mixture)",
    "weight_dynamic": "weight_dynamic  (mixture)",
}
NEUTRAL = {"kappa": 1.0}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def _windows(spec, mouse):
    root = RESULTS_SLIDING_ROOT / spec.directory / mouse / WORKFLOW_DIRECTORY
    windows = sorted(root.glob("window_*"))
    if len(windows) != fig25.EXPECTED_WINDOWS[mouse]:
        raise ValueError(f"{spec.model_id} {mouse}: {len(windows)} windows, expected {fig25.EXPECTED_WINDOWS[mouse]}")
    return [(int(re.match(r"window_(\d+)_", w.name).group(1)), w) for w in windows]


def _multistart_winner(window_dir: Path) -> dict:
    for path in (window_dir / "starts" / "multistart_summary.json", window_dir / "fit_result.json"):
        if path.is_file():
            summary = json.loads(path.read_text(encoding="utf-8"))
            winner_id = summary.get("winner_start_id")
            run = next((r for r in summary.get("runs", []) if r.get("start_id") == winner_id), None)
            if run is not None:
                return run
    raise ValueError(f"{window_dir}: no multistart winner")


def _standard_values(model_id: str, window_dir: Path) -> dict[str, float]:
    names = EXTRA_PARAMETER_NAMES.get(model_id) or CONFIG_MODEL_BY_ID[model_id].parameter_names
    vector = np.asarray(_multistart_winner(window_dir)["best_constrained_parameters"], dtype=float)
    if vector.shape != (len(names),) or not np.isfinite(vector).all():
        raise ValueError(f"{window_dir}: bad parameter vector {vector}")
    raw = dict(zip(names, vector))
    summary_path = window_dir / "model_output_summary.json"  # cross-check where the runner wrote one
    if summary_path.is_file():
        fitted = json.loads(summary_path.read_text(encoding="utf-8")).get("fitted_parameters") \
            or json.loads(summary_path.read_text(encoding="utf-8")).get("static_parameters") or {}
        for name, value in raw.items():
            if name in fitted and not np.isclose(fitted[name], value, rtol=1e-9, atol=1e-12):
                raise ValueError(f"{window_dir}: {name} winner {value} != summary {fitted[name]}")
    values = {}
    for name, value in raw.items():
        if name == "a":
            values["alpha"] = float(_sigmoid(value))
        elif name == "eta_logit":
            values["eta"] = float(_sigmoid(value))
        elif name == "ah" and model_id in STATIC_HAZARD_MODELS:
            values["hazard"] = float(_sigmoid(value))
        else:
            values[name] = float(value)
    return values


M5_PACKAGES = {  # model_id -> (src package, names of the mixture weights in checkpoint order, complement)
    "m5_pure_joint_dynamic_wslsHist_action_hist": ("m5_pure_joint_history_v1", ("weight_action", "weight_wsls"), "weight_dynamic"),
    "m5_joint_dynamic_wslsHist_action_hist": ("m5_joint_history_v1", ("weight_action", "weight_wsls"), "weight_dynamic"),
    "m5_joint_wslsHist_action_hist": ("m5_wsls_action_history_v1", ("weight_action",), "weight_wsls"),
    "m5_joint_dynamic_action_hist": ("m5_dynamic_action_history_v1", ("weight_action",), "weight_dynamic"),
    "m5_joint_dynamic_wslsHist": ("m5_dynamic_wsls_history_v1", ("weight_wsls",), "weight_dynamic"),
}


def _m5_values(model_id: str, window_dir: Path) -> dict[str, float]:
    """Decode the selected best checkpoint with the model package's own decoder."""
    import importlib
    import torch

    if str(REPO / "src") not in sys.path:
        sys.path.insert(0, str(REPO / "src"))
    package, weight_names, complement = M5_PACKAGES[model_id]
    module = importlib.import_module(f"{package}.parameters")
    settings = json.loads((window_dir / "window_manifest.json").read_text(encoding="utf-8"))
    settings = settings["fingerprint"]["inputs"]["model_settings"]
    fit = json.loads((window_dir / "fit_result.json").read_text(encoding="utf-8"))
    best = fit["best_checkpoint"]
    if best["mode"] != "joint" or len(best["weights"]) != len(weight_names):
        raise ValueError(f"{window_dir}: unexpected checkpoint {best}")
    decoded = module.decode(torch.tensor(best["raw"], dtype=torch.float64),
                            lapse_max=settings["lapse_max"], epsilon=settings["parameter_epsilon"])
    values = {}
    for name in module.PARAMETER_ORDER:
        if name.startswith("weight_"):
            continue
        source = decoded if hasattr(decoded, name) else decoded.common
        value = float(getattr(source, name))
        if name.endswith("_logit"):
            values["alpha_" + name[:-len("_logit")]] = float(_sigmoid(value))
        else:
            values[name] = value
    weights = dict(zip(weight_names, map(float, best["weights"])))
    weights[complement] = 1.0 - sum(weights.values())
    values.update({name: weights[name] for name in ("weight_action", "weight_wsls", "weight_dynamic") if name in weights})
    # sanity check of the transforms against a logged row with the same training NLL (rows on a
    # flat ridge can share the NLL to 1e-10 yet differ slightly, hence the loose tolerance)
    history = pd.read_csv(window_dir / "parameter_history.csv")
    match = history[np.isclose(history["mean_nll"], float(fit["recalculated_best_training_mean_nll"]), rtol=0, atol=1e-10)]
    names = [n for n in values if n in history.columns]
    if len(match) and names:
        gap = np.abs(match[names].to_numpy(float) - np.array([values[n] for n in names]))
        allowed = 1e-3 * np.abs(np.array([values[n] for n in names])) + 1e-5  # boundary values ~0
        worst = (gap / allowed).max(axis=1).min()
        if worst > 1:
            raise ValueError(f"{window_dir}: decoded parameters differ from every same-NLL history row ({worst:.2e})")
    return values


def _converged(model_id: str, window_dir: Path) -> bool:
    """Convergence flag of the selected fit (M5: fit_result.json; others: the multistart winner)."""
    if model_id.startswith("m5_"):
        return bool(json.loads((window_dir / "fit_result.json").read_text(encoding="utf-8"))["converged"])
    return bool(_multistart_winner(window_dir)["converged"])


def load() -> pd.DataFrame:
    rows = []
    for spec in fig25.MODEL_SPECS:
        for mouse in MICE:
            for window_id, window_dir in _windows(spec, mouse):
                values = (_m5_values(spec.model_id, window_dir) if spec.model_id.startswith("m5_")
                          else _standard_values(spec.model_id, window_dir))
                converged = _converged(spec.model_id, window_dir)
                rows += [dict(model_id=spec.model_id, label=spec.label, subject=mouse, window_id=window_id,
                              parameter=name, value=value, converged=converged) for name, value in values.items()]
    frame = pd.DataFrame(rows)
    if not np.isfinite(frame["value"]).all():
        raise ValueError("non-finite parameter values")
    frame["kind"] = "fitted"
    return frame


# ---------------------------------------------------------------- derived rows
NOISE_DURATIONS = (0.5, 2.0)  # s; ~ the short / long category means of all four mice (task_moments)
RUN_CENTER, RUN_CAP = 23, 65  # hazard h(r) = sigmoid(ah + bh (r - 23)); constant h(65) beyond the cap
RUN_LENGTHS = np.arange(1, RUN_CAP + 1, dtype=float)
HAZARD_ROW = "hazard_curve"
INACTIVE_WEIGHT = 1e-12  # an M5 mixture weight at or below this is an inactive (unfitted) component
COMPONENT_PARAMETERS = {
    "weight_action": ("alpha_action",),
    "weight_wsls": ("alpha_wsls",),
    "weight_dynamic": ("ah", "delta0", "bh", HAZARD_ROW, "median_duration"),
}
DESCRIPTION.update({
    "sigma_0.5": "σ(0.5 s) = √(w·0.5² + s0²)  (s)\n[derived] sensory noise SD",
    "sigma_2.0": "σ(2.0 s) = √(w·2.0² + s0²)  (s)\n[derived] sensory noise SD",
    "median_duration": "median block duration (trials)\n[derived from ah, bh]",
    HAZARD_ROW: "hazard h(r) = σ(ah + bh·(r − 23))\n[derived from ah, bh]",
})


def _stable_sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(x, dtype=float)))


def hazard_curves(ah, bh) -> np.ndarray:
    """One row per window: biased-state hazard at run lengths 1..65."""
    return _stable_sigmoid(np.asarray(ah, float)[:, None] + np.asarray(bh, float)[:, None] * (RUN_LENGTHS - RUN_CENTER))


def median_duration(ah: float, bh: float) -> float:
    """Smallest r with survival P(L > r) <= 0.5 under the capped-tail law (log-survival, no underflow)."""
    logit = ah + bh * (RUN_LENGTHS - RUN_CENTER)
    log_stay = -np.logaddexp(0.0, logit)  # log(1 - h)
    log_survival = np.cumsum(log_stay)
    below = np.flatnonzero(log_survival <= np.log(0.5))
    if len(below):
        return float(RUN_LENGTHS[below[0]])
    if log_stay[-1] == 0.0:
        raise ValueError(f"hazard 0 at the cap (ah={ah}, bh={bh}): median duration undefined")
    return float(RUN_CAP + np.ceil((np.log(0.5) - log_survival[-1]) / log_stay[-1]))


def add_derived(frame: pd.DataFrame) -> pd.DataFrame:
    """Append sensory-noise and median-duration rows; flag windows of inactive M5 components."""
    keys = ["model_id", "label", "subject", "window_id"]
    wide = frame.pivot_table(index=keys, columns="parameter", values="value").reset_index()
    conv = frame.groupby(keys)["converged"].first().reset_index()
    wide = wide.merge(conv, on=keys, how="left")
    keys = keys + ["converged"]
    extra = []
    if {"w", "s0"} <= set(wide.columns):
        d = wide.dropna(subset=["w", "s0"])
        for duration in NOISE_DURATIONS:
            extra.append(d[keys].assign(parameter=f"sigma_{duration:.1f}",
                                        value=np.sqrt(d["w"] * duration ** 2 + d["s0"] ** 2)))
    d = wide.dropna(subset=["bh"])
    extra.append(d[keys].assign(parameter="median_duration",
                                value=[median_duration(a, b) for a, b in zip(d["ah"], d["bh"])]))
    out = pd.concat([frame] + [e.assign(kind="derived") for e in extra], ignore_index=True)
    out["active"] = True
    for weight, parameters in COMPONENT_PARAMETERS.items():
        if weight not in wide.columns:
            continue
        idle = wide[wide[weight].le(INACTIVE_WEIGHT)][keys]
        flagged = out.merge(idle.assign(_idle=True), on=keys, how="left")["_idle"].eq(True).to_numpy()
        out.loc[flagged & out["parameter"].isin(parameters).to_numpy(), "active"] = False
    if not np.isfinite(out["value"]).all():
        raise ValueError("non-finite derived values")
    return out


def _fitted(frame: pd.DataFrame) -> list[str]:
    return list(dict.fromkeys(frame[frame["kind"].eq("fitted")]["parameter"]))


def row_order(parameters: list[str]) -> list[str]:
    rows = []
    for name in parameters:
        rows.append(name)
        if name == "s0":
            rows += [f"sigma_{d:.1f}" for d in NOISE_DURATIONS]
        if name == "bh":
            rows += [HAZARD_ROW, "median_duration"]
    return rows


# ---------------------------------------------------------------- aggregation
def _mean(values) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else np.nan


def _sem(values) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else np.nan


BIN_STARTS = np.round(np.arange(0, 1 - BIN_WIDTH + 1e-9, BIN_STEP), 10)
BIN_CENTRES = BIN_STARTS + BIN_WIDTH / 2


def _bin_masks(n_windows: int) -> list[np.ndarray]:
    """Positions (k+0.5)/n come from the subject's COMPLETE window sequence, so excluding a
    window never shifts the others into a different bin."""
    position = (np.arange(n_windows) + 0.5) / n_windows
    return [(position >= lo) & (position < lo + BIN_WIDTH) for lo in BIN_STARTS]


def _masked_values(d: pd.DataFrame) -> np.ndarray:
    return np.where(d["active"].to_numpy(), d["value"].to_numpy(float), np.nan)


def sliding_bins(d: pd.DataFrame) -> pd.DataFrame:
    per_subject = {}
    for mouse in MICE:
        dm = d[d["subject"].eq(mouse)].sort_values("window_id")
        values = _masked_values(dm)
        per_subject[mouse] = [_mean(values[m]) for m in _bin_masks(len(dm))]
    return pd.DataFrame(per_subject, index=BIN_CENTRES)


# ---------------------------------------------------------------- drawing
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(False)
    ax.tick_params(labelsize=7)


def _row_ylim(ax, values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return
    lo, hi = values.min(), values.max()
    pad = 0.08 * (hi - lo) if hi > lo else (abs(hi) * 0.1 or 0.1)
    ax.set_ylim(lo - pad, hi + pad)


def _shade(color: str, t: float):
    """t = 0 (early, light) ... 1 (late, dark): white tint -> full hue -> darkened hue; opaque."""
    rgb = np.array(matplotlib.colors.to_rgb(color))
    if t < 0.6:
        return tuple(rgb + (1 - rgb) * 0.72 * (1 - t / 0.6))
    return tuple(rgb * (1 - 0.45 * (t - 0.6) / 0.4))


def _half_crossing(curve: np.ndarray) -> float | None:
    """Run length where the curve first rises through 0.5 inside 1..65 (linear interpolation), else None."""
    up = np.flatnonzero((curve[:-1] < 0.5) & (curve[1:] >= 0.5))
    if not len(up):
        return None
    i = up[0]
    return float(RUN_LENGTHS[i] + (0.5 - curve[i]) / (curve[i + 1] - curve[i]))


def scalar_row(ax_mean, ax_time, ax_pool, d: pd.DataFrame, name: str) -> int:
    """Draw one scalar row; returns the number of excluded (inactive) windows."""
    subject_means = []
    for x, mouse in enumerate(MICE):
        v = _masked_values(d[d["subject"].eq(mouse)])
        subject_means.append(_mean(v))
        ax_mean.errorbar(x, _mean(v), yerr=_sem(v), fmt=STYLE[mouse]["marker"], color=STYLE[mouse]["color"],
                         ms=6, capsize=3, lw=1.2)
    ax_mean.errorbar(len(MICE), _mean(subject_means), yerr=_sem(subject_means), fmt="o",
                     color=POOLED_COLOR, ms=7, capsize=3, lw=1.6)
    ax_mean.scatter(np.full(len(MICE), len(MICE)) + np.linspace(-0.18, 0.18, len(MICE)), subject_means,
                    s=10, c=[STYLE[m]["color"] for m in MICE], zorder=3, linewidths=0)
    ax_mean.set_xticks(range(len(MICE) + 1), list(MICE) + ["Pooled"], fontsize=7)
    ax_mean.set_xlim(-0.6, len(MICE) + 0.6)
    for mouse in MICE:
        dm = d[d["subject"].eq(mouse)].sort_values("window_id")
        active = dm["active"].to_numpy()
        x, y = dm["window_id"].to_numpy(float), dm["value"].to_numpy(float)
        ax_time.scatter(x[active], y[active], s=11, marker=STYLE[mouse]["marker"], color=STYLE[mouse]["color"],
                        alpha=0.45, linewidths=0)
        if (~active).any():  # status marks along the bottom edge; their stored values are not plotted
            ax_time.scatter(x[~active], np.full((~active).sum(), 0.03), s=16, marker=STYLE[mouse]["marker"],
                            facecolors="none", edgecolors=STYLE[mouse]["color"], linewidths=0.8,
                            transform=ax_time.get_xaxis_transform(), clip_on=False)
        if active.sum() >= 5:
            smooth = lowess(y[active], x[active], frac=LOWESS_FRAC, return_sorted=True)
            ax_time.plot(smooth[:, 0], smooth[:, 1], color=STYLE[mouse]["color"], lw=2)
    ax_time.set_xlim(0, max(fig25.EXPECTED_WINDOWS.values()) + 1)
    _row_ylim(ax_time, _masked_values(d))
    binned = sliding_bins(d)
    for mouse in MICE:
        ax_pool.plot(100 * BIN_CENTRES, binned[mouse], color=STYLE[mouse]["color"], lw=0.8, alpha=0.5,
                     marker=STYLE[mouse]["marker"], ms=2.5)
    mean = binned.apply(_mean, axis=1).to_numpy()
    sem = binned.apply(_sem, axis=1).to_numpy()
    ax_pool.fill_between(100 * BIN_CENTRES, mean - sem, mean + sem, color=POOLED_COLOR, alpha=0.15, lw=0)
    ax_pool.plot(100 * BIN_CENTRES, mean, color=POOLED_COLOR, lw=2, marker="o", ms=3.5)
    for ax in (ax_mean, ax_time, ax_pool):
        if name in NEUTRAL:
            ax.axhline(NEUTRAL[name], color="0.55", ls="--", lw=0.8)
    return int((~d["active"]).sum())


def hazard_row(figure, ax_mean, cell_time, ax_pool, wide: pd.DataFrame) -> tuple[list, int]:
    """Panel 1: mean hazard curve per subject + pooled; panel 2: per-subject sliding-bin curves,
    light (early) -> dark (late); panel 3: the same bins pooled across subjects. Curves are averaged
    window-wise (never sigmoid of averaged parameters); inactive windows are excluded."""
    curves, subject_curves, bin_curves = {}, {}, {}
    for mouse in MICE:
        dm = wide[wide["subject"].eq(mouse)].sort_values("window_id")
        c = hazard_curves(dm["ah"], dm["bh"])
        c[~dm["active"].to_numpy()] = np.nan
        curves[mouse] = c
        subject_curves[mouse] = np.array([_mean(col) for col in c.T])
        bin_curves[mouse] = [np.array([_mean(col) for col in c[m].T]) for m in _bin_masks(len(dm))]
    for mouse in MICE:
        ax_mean.plot(RUN_LENGTHS, subject_curves[mouse], color=STYLE[mouse]["color"], lw=1.4)
    stack = np.vstack([subject_curves[m] for m in MICE])
    mean = np.array([_mean(col) for col in stack.T])
    sem = np.array([_sem(col) for col in stack.T])
    ax_mean.fill_between(RUN_LENGTHS, mean - sem, mean + sem, color=POOLED_COLOR, alpha=0.15, lw=0)
    ax_mean.plot(RUN_LENGTHS, mean, color=POOLED_COLOR, lw=2)
    ax_mean.set_xlabel("run length r (trials in block)", fontsize=7)

    mini = cell_time.subgridspec(1, len(MICE), wspace=0.08)
    mini_axes = [figure.add_subplot(mini[0, i]) for i in range(len(MICE))]
    shades = np.linspace(0, 1, len(BIN_CENTRES))
    for i, (ax, mouse) in enumerate(zip(mini_axes, MICE)):
        for t, curve in zip(shades, bin_curves[mouse]):
            color = _shade(STYLE[mouse]["color"], t)
            ax.plot(RUN_LENGTHS, curve, color=color, lw=1.2)
            crossing = _half_crossing(curve)
            if crossing is not None:
                ax.plot(crossing, 0.5, "o", color=color, ms=3.5, mec="white", mew=0.4, zorder=3)
        ax.set_title(mouse, fontsize=7.5, color=STYLE[mouse]["color"], pad=2)
        ax.set_xlabel("run length r", fontsize=7)
        if i:
            ax.tick_params(labelleft=False)
    pooled_bins = []
    for b in range(len(BIN_CENTRES)):
        rows = np.vstack([bin_curves[m][b] for m in MICE])
        pooled_bins.append(np.array([_mean(col) for col in rows.T]))
    for t, centre, curve in zip(shades, BIN_CENTRES, pooled_bins):
        color = _shade(POOLED_COLOR if t >= 0.6 else "#555555", t)
        ax_pool.plot(RUN_LENGTHS, curve, color=color, lw=1.4)
        crossing = _half_crossing(curve)
        if crossing is not None:
            ax_pool.plot(crossing, 0.5, "o", color=color, ms=4, mec="white", mew=0.4, zorder=3)
    key = [Line2D([], [], color=_shade("#555555", t), lw=2, label=f"{100 * c:.0f} %")
           for t, c in zip(shades[[0, 4, 8]], BIN_CENTRES[[0, 4, 8]])]
    key.append(Line2D([], [], color="0.4", marker="o", ls="", ms=4, label="h = 0.5 crossing"))
    ax_pool.legend(handles=key, title="bin centre (early → late)", fontsize=6, title_fontsize=6, frameon=False,
                   loc="upper left")
    ax_pool.set_xlabel("run length r (trials in block)", fontsize=7)
    axes = [ax_mean, ax_pool] + mini_axes
    for ax in axes:
        ax.set_ylim(0, 1.02)
        ax.set_xlim(1, RUN_CAP)
        ax.axhline(0.5, color="0.75", ls=":", lw=0.7)
    return axes, int((~wide["active"]).sum())


def model_page(frame: pd.DataFrame, spec, page_number: int):
    rows = row_order(_fitted(frame))
    n = len(rows)
    height = 1.95 * n + 1.6
    fitted = _fitted(frame)
    n_pairs = len(covariation.detail_pairs(covariation.pooled(covariation.pair_stats(frame, fitted, MICE))))
    cov_height = sum(covariation.section_heights(len(fitted), n_pairs)) + 1.4
    page = plt.figure(figsize=(PAGE_WIDTH, height + cov_height), layout="constrained")
    header, figure, cov_figure = page.subfigures(3, 1, height_ratios=(0.7, height - 0.7, cov_height))
    grid = figure.add_gridspec(n, 3, width_ratios=(1.0, 2.3, 1.5))
    excluded = {}
    for row, name in enumerate(rows):
        ax_mean = figure.add_subplot(grid[row, 0])
        ax_pool = figure.add_subplot(grid[row, 2])
        if name == HAZARD_ROW:
            hazard_d = frame[frame["parameter"].isin(["ah", "bh"])]
            wide = hazard_d.pivot_table(index=["subject", "window_id"], columns="parameter",
                                        values="value").reset_index()
            active = hazard_d[hazard_d["parameter"].eq("ah")].set_index(["subject", "window_id"])["active"]
            wide["active"] = active.reindex(pd.MultiIndex.from_frame(wide[["subject", "window_id"]])).to_numpy()
            axes, _ = hazard_row(figure, ax_mean, grid[row, 1], ax_pool, wide)
            ax_pool.set_title("Pooled hazard per 20 % bin (light = early, dark = late)", fontsize=8, loc="left")
            ax_mean.set_title("Mean hazard curve (± SEM over subjects)", fontsize=8, loc="left")
            for ax in axes:
                _style(ax)
        else:
            ax_time = figure.add_subplot(grid[row, 1])
            d = frame[frame["parameter"].eq(name)]
            excluded[name] = scalar_row(ax_mean, ax_time, ax_pool, d, name)
            for ax in (ax_mean, ax_time, ax_pool):
                _style(ax)
            ax_pool.set_xlim(0, 100)
            ax_pool.set_xticks([10, 30, 50, 70, 90])
            if row == 0:
                ax_mean.set_title("Mean ± SEM across windows", fontsize=9, loc="left")
                ax_time.set_title("Chronology per subject (dots = windows, line = LOWESS)", fontsize=9, loc="left")
                ax_pool.set_title("Pooled: 20 % bins, 10 % step (mean ± SEM over subjects)", fontsize=9,
                                  loc="left")
            if row == n - 1:
                ax_time.set_xlabel("Sliding window (chronological order)", fontsize=8)
                ax_pool.set_xlabel("Bin centre (% of each subject's windows)", fontsize=8)
        ax_mean.set_ylabel(DESCRIPTION.get(name, name), fontsize=7.5)
    handles = [Line2D([], [], color=STYLE[m]["color"], marker=STYLE[m]["marker"], lw=2, label=m) for m in MICE]
    handles.append(Line2D([], [], color=POOLED_COLOR, marker="o", lw=2, label="Pooled"))
    inactive = max(excluded.values(), default=0)
    if inactive:
        handles.append(Line2D([], [], color="0.4", marker="o", mfc="none", ls="",
                              label="inactive window (mixture weight = 0): excluded, value not shown"))
    figure.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=8)
    n_fitted = frame[frame["kind"].eq("fitted")]["parameter"].nunique()
    note = f"; windows with an inactive component excluded from its rows (up to {inactive})" if inactive else ""
    header.text(0.5, 0.68, spec.label, ha="center", va="center", fontsize=13, fontweight="bold")
    header.text(0.5, 0.25,
                f"Model {page_number}/{len(fig25.MODEL_SPECS)} ({spec.model_id}); {n_fitted} fitted parameters + {n - n_fitted} derived "
                "rows; " + ", ".join(f"{m} {fig25.EXPECTED_WINDOWS[m]}" for m in MICE) + " windows" + note,
                ha="center", va="center", fontsize=8.5, color="0.3")
    stats, _, _ = covariation.draw_section(cov_figure, frame, fitted, MICE, STYLE, POOLED_COLOR, spec.label)
    page.covariation_stats = stats.assign(model_id=spec.model_id, label=spec.label)
    return page


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frame = add_derived(load())
    frame.to_csv(OUT / CSV_NAME, index=False)
    pair_tables = []
    with PdfPages(OUT / PDF_NAME) as pdf:
        for page, spec in enumerate(fig25.MODEL_SPECS, start=1):
            subset = frame[frame["model_id"].eq(spec.model_id)]
            figure = model_page(subset, spec, page)
            pair_tables.append(figure.covariation_stats)
            pdf.savefig(figure)
            plt.close(figure)
            print(f"page {page:2d}: {spec.label}  ({len(row_order(_fitted(subset)))} rows, "
                  f"{int((~subset.active).sum())} masked values)")
    pairs = pd.concat(pair_tables, ignore_index=True)
    pairs[["model_id", "label"] + [c for c in pairs.columns if c not in ("model_id", "label")]].to_csv(
        OUT / PAIRS_CSV_NAME, index=False)
    print(OUT / PDF_NAME)


if __name__ == "__main__":
    main()
