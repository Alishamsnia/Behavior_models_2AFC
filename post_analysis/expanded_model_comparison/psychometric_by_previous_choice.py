"""Raw-behaviour check of the sensory-noise / action-history trade-off (page 14 model).

Question: when the sensory + action-history model (M1_action_kernel_v1, page 14 of
model_parameters_6mice_22models.pdf) gives a subject high sensory noise, is the
psychometric curve really flat, or is it two steep curves (after a long choice /
after a short choice) pulled apart by choice repetition, which flatten only when
pooled?

Data: for each subject, the held-out test session of every sliding window (window k
tests chronological session k + 12), read from the window's trial_predictions.csv:
model-evaluated trials in LONG and SHORT blocks only (neutral-block trials are
dropped). The windows are split into early / middle / late thirds, so the columns
line up with the window axis of page 14.
"Previous choice" = the choice on the immediately preceding trial of the same
session (taken from the full trial sequence, so it may be a neutral-block trial);
trials whose preceding trial had no valid choice, or that open a session, are dropped.

Sessions: test sessions only, so every session appears exactly once (no overlap
between windows, unlike the training sets, which share 8 of 9 sessions). Sessions
1-12 are never a test session and are not shown.

Per panel: P(choose long) vs duration (log axis) after a long choice (vermillion)
and after a short choice (blue). Bins follow the previous figures
(m0_sensory_v1.analysis.four_bin_psychometric_summary): short and long trials are
quantile-binned separately into 4 bins each after N(0, 1e-6) jitter (seed 42),
once per subject, so every third and both curves share the bins; x = mean duration
of the bin. Point = mean over sessions of the per-session P(long) in that bin,
+/- SEM over sessions. No line joins the short and long bins (no durations between
the categories). Bin points with trials from fewer than 3 sessions are omitted
(e.g. MC16 test sessions 13-33 have no durations near the category boundary).
Right columns: one logistic regression per third,
  logit P(long) = b0 + b_dur * log(duration) + b_prev * [previous choice long]
b_dur (sensitivity, with the previous choice held fixed) and b_prev (repetition:
log-odds shift after a long vs a short choice), +/- 95 % CI, fitted twice: on all
trials and on the easy bins only (short bins 1-3, long bins 2-4; the bin of each
category next to the boundary dropped), so that every third covers the same
durations. The formulas are printed at the bottom of the figure. In long/short blocks
the previous choice also tracks the block, so b_prev includes block-prior learning
as well as pure choice repetition. Descriptive: trials are not independent.

Output: results_post_analysis/expanded_model_comparison/pooled/parameters/
        psychometric_by_previous_choice.pdf

  python post_analysis/expanded_model_comparison/psychometric_by_previous_choice.py [--mice MC16 MC06]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from post_analysis.common import RESULTS_SLIDING_ROOT  # noqa: E402
from post_analysis.expanded_model_comparison.config import WORKFLOW_DIRECTORY  # noqa: E402

MODEL_DIRECTORY = "M1_action_kernel_v1"  # page 14: sensory_actionHistory_lapse
MODEL_ID = "m1_action_kernel"
PARAMETER_CSV = "model_parameters_6mice_22models_windows.csv"  # written by pooled_parameter_pages_6mice.py
NOISE_COLOR = {"sigma_0.5": "#E69F00", "sigma_2.0": "#CC79A7"}  # Okabe-Ito amber / reddish purple
NOISE_LABEL = {"sigma_0.5": "σ(0.5 s)", "sigma_2.0": "σ(2.0 s)"}
OUT = REPO / "results_post_analysis" / "expanded_model_comparison" / "pooled" / "parameters"
PDF_NAME = "psychometric_by_previous_choice.pdf"
BLOCKS = ("long_block", "short_block")  # neutral blocks excluded
DEFAULT_MICE = ("MC16", "MC06")  # MC16 = high-noise subject, MC06 = reference
THIRDS = ("early", "middle", "late")
BINS_PER_TYPE = 4  # per trial type (short / long), as in the previous psychometric figures
TEST_RANK_OFFSET = 12  # window k tests chronological session k + 12
MIN_SESSIONS = 3  # a bin point needs trials from at least this many sessions (else omitted)
# easy bins: drop the bin of each category next to the boundary (short bin 4, long bin 1), so every
# third of every subject covers the same durations (MC16 test sessions 13-33 have no near-boundary trials)
EASY_BINS = (0, 1, 2, 5, 6, 7)
FIT_COLOR = {"all": "#222222", "easy": "#009E73"}
FIT_LABEL = {"all": "all 8 bins", "easy": "easy bins only (short 1–3, long 2–4)"}
COLUMNS = ["session_id", "chronological_rank", "trial_index", "duration_s", "choice_long", "choice_valid",
           "model_evaluated", "split_role", "block_type", "trial_type"]
COLOR = {"long": "#D55E00", "short": "#0072B2"}  # Okabe-Ito
LABEL = {"long": "after a LONG choice", "short": "after a SHORT choice"}


def load_test_trials(mouse: str) -> pd.DataFrame:
    """Held-out test-session trials of every window, with the previous choice and the window third."""
    root = RESULTS_SLIDING_ROOT / MODEL_DIRECTORY / mouse / WORKFLOW_DIRECTORY
    windows = sorted(root.glob("window_*"))
    if not windows:
        raise FileNotFoundError(root)
    parts = []
    for position, window in enumerate(windows):
        t = pd.read_csv(window / "trial_predictions.csv", usecols=COLUMNS)
        t = t[t["split_role"].eq("test")].sort_values("trial_index")
        if t["session_id"].nunique() != 1:
            raise ValueError(f"{window}: expected one test session")
        previous = t["choice_long"].shift(1)
        previous_ok = (t["trial_index"].diff().eq(1) & t["choice_valid"].shift(1).eq(1)).to_numpy()
        t = t.assign(previous_long=np.where(previous_ok, previous, np.nan), window_position=position)
        keep = t["model_evaluated"].astype(bool) & t["choice_valid"].eq(1) & t["block_type"].isin(BLOCKS)
        parts.append(t[keep & t["previous_long"].notna()])
    trials = assign_bins(pd.concat(parts, ignore_index=True))
    n = len(windows)
    trials["third"] = pd.Categorical([THIRDS[min(3 * p // n, 2)] for p in trials["window_position"]], THIRDS)
    trials.attrs["n_windows"] = n
    trials.attrs["third_windows"] = {third: [p + 1 for p in range(n) if THIRDS[min(3 * p // n, 2)] == third]
                                     for third in THIRDS}
    return trials


def assign_bins(trials: pd.DataFrame) -> pd.DataFrame:
    """4 quantile bins within short and within long trials (bin_order 0-3 short, 4-7 long), as in
    m0_sensory_v1.analysis.four_bin_psychometric_summary (N(0, 1e-6) jitter, seed 42)."""
    trials = trials.sort_values(["chronological_rank", "trial_index"]).reset_index(drop=True)
    trials["bin_order"] = -1
    for offset, trial_type in ((0, "short"), (BINS_PER_TYPE, "long")):
        rows = trials.index[trials["trial_type"].eq(trial_type)]
        jitter = np.random.RandomState(42).normal(0.0, 1e-6, len(rows))
        labels = pd.qcut(trials.loc[rows, "duration_s"].to_numpy(float) + jitter, q=BINS_PER_TYPE,
                         labels=False, duplicates="drop")
        if len(np.unique(labels)) != BINS_PER_TYPE:
            raise ValueError(f"expected {BINS_PER_TYPE} {trial_type} bins")
        trials.loc[rows, "bin_order"] = np.asarray(labels, dtype=int) + offset
    if (trials["bin_order"] < 0).any():
        raise ValueError("trials without a short/long trial type")
    trials.attrs["bin_centre"] = trials.groupby("bin_order")["duration_s"].mean()
    return trials


def binned(trials: pd.DataFrame) -> pd.DataFrame:
    """Session-balanced: per-session P(long) per bin, then mean +/- SEM over sessions."""
    per_session = trials.groupby(["bin_order", "session_id"])["choice_long"].mean()
    out = per_session.groupby("bin_order").agg(p="mean", se="sem", n_sessions="size")
    return out[out["n_sessions"] >= MIN_SESSIONS]


def logistic(d: pd.DataFrame) -> dict:
    columns = {"log_duration": np.log(d["duration_s"].to_numpy(float)),
               "previous_long": d["previous_long"].to_numpy(float)}
    X = sm.add_constant(pd.DataFrame(columns))
    fit = sm.GLM(d["choice_long"].to_numpy(float), X, family=sm.families.Binomial()).fit()
    ci = fit.conf_int()
    return {name: (fit.params[name], ci.loc[name, 0], ci.loc[name, 1]) for name in columns}


def psychometric_panel(ax, trials: pd.DataFrame, centres: pd.Series, title: str) -> None:
    subsets = {"long": trials[trials["previous_long"].eq(1)], "short": trials[trials["previous_long"].eq(0)]}
    for key, d in subsets.items():
        b = binned(d)
        x = centres.reindex(b.index).to_numpy() * {"long": 0.985, "short": 1.015}[key]  # keep error bars apart
        ax.errorbar(x, b["p"], yerr=b["se"], fmt="o", ms=4, color=COLOR[key], capsize=0, lw=1,
                    zorder=3, mec="white", mew=0.4)
        for side in (b.index < BINS_PER_TYPE, b.index >= BINS_PER_TYPE):  # short bins, long bins: no bridge
            ax.plot(x[side], b["p"].to_numpy()[side], color=COLOR[key], lw=1.4)
    ax.set_xscale("log")
    ax.set_ylim(-0.02, 1.02)
    ax.axhline(0.5, color="0.8", lw=0.7, zorder=0)
    low, high = centres.min(), centres.max()
    ax.set_xlim(low * 0.85, high * 1.12)
    ticks = [t for t in (0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 2.5) if low * 0.85 <= t <= high * 1.12]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    n_long, n_short = int(subsets["long"].shape[0]), int(subsets["short"].shape[0])
    ax.set_title(title, fontsize=9, loc="left")
    ax.text(0.98, 0.04, f"n = {len(trials)} trials\nafter long {n_long} / after short {n_short}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color="0.35")


def model_parameters(mouse: str, n_windows: int) -> pd.DataFrame:
    """Page-14 fitted values per window (same numbers as the parameter pages), with the window third."""
    frame = pd.read_csv(OUT / PARAMETER_CSV)
    d = frame[frame["model_id"].eq(MODEL_ID) & frame["subject"].eq(mouse)]
    wide = d.pivot_table(index="window_id", columns="parameter", values="value")
    if list(wide.index) != list(range(1, n_windows + 1)):
        raise ValueError(f"{mouse}: parameter windows {list(wide.index)[:3]}... do not match {n_windows} windows")
    wide["third"] = [THIRDS[min(3 * (k - 1) // n_windows, 2)] for k in wide.index]
    return wide


def model_panel(ax, wide: pd.DataFrame, names, colors, labels, ylabel, title) -> None:
    x = np.arange(len(THIRDS))
    for i, name in enumerate(names):
        g = wide.groupby("third", observed=True)[name]
        mean, sem = g.mean().reindex(THIRDS), g.sem().reindex(THIRDS)
        dx = (i - (len(names) - 1) / 2) * 0.14
        ax.errorbar(x + dx, mean, yerr=sem, fmt="o-", color=colors[name], ms=5, capsize=2, lw=1.3,
                    label=labels[name])
    ax.set_xticks(x, THIRDS)
    ax.set_ylabel(ylabel, fontsize=7.5)
    ax.set_title(title, fontsize=8.5, loc="left")
    if len(names) > 1:
        ax.legend(fontsize=6.5, frameon=False, loc="best")


def coefficient_panel(ax_slope, ax_shift, fits: dict) -> None:
    """fits[set][third] for set in ('all', 'easy')."""
    x = np.arange(len(THIRDS))
    for ax, name in ((ax_slope, "log_duration"), (ax_shift, "previous_long")):
        for fit_set, dx in (("all", -0.07), ("easy", 0.07)):
            est = np.array([fits[fit_set][t][name] for t in THIRDS])
            ax.errorbar(x + dx, est[:, 0], yerr=[est[:, 0] - est[:, 1], est[:, 2] - est[:, 0]], fmt="o-",
                        color=FIT_COLOR[fit_set], ms=5, capsize=2, lw=1.3, label=FIT_LABEL[fit_set])
    ax_slope.set_xticks(x, THIRDS)
    ax_slope.set_ylabel("b_dur  (log-odds per unit log duration)", fontsize=7.5)
    ax_slope.set_title("Mouse: sensitivity b_dur", fontsize=9, loc="left")
    ax_slope.legend(fontsize=6.5, frameon=False, loc="best")
    ax_shift.axhline(0, color="0.7", lw=0.8)
    ax_shift.set_xticks(x, THIRDS)
    ax_shift.set_ylabel("b_prev  (log-odds shift after a long choice)", fontsize=7.5)
    ax_shift.set_title("Mouse: repetition b_prev", fontsize=9, loc="left")


FORMULAS = (
    ("Points",
     r"$\hat{P}_b = \frac{1}{S_b}\,\Sigma_s\, n^{\mathrm{long}}_{b,s}\,/\,n_{b,s}$     error bar = SEM over the $S_b$ sessions",
     "Session-balanced, as in the previous psychometric figures. b = bin (short and long trials each cut into 4 "
     "duration quantiles, once per subject); s = test session; n_b,s = trials, n^long_b,s = long choices; "
     "points with S_b < 3 sessions omitted."),
    ("Logistic fit (per third)",
     r"$\mathrm{logit}\,P(\mathrm{long}) = b_0 + b_{\mathrm{dur}}\,\ln(\mathrm{duration}) + b_{\mathrm{prev}}\,c_{t-1}$",
     "c_t-1 = 1 if the choice on the preceding trial was long, 0 if short. Fitted by maximum likelihood (binomial GLM) "
     "on all trials of the third, not on the bin points. Error bars = 95 % confidence intervals."),
    ("Sensitivity",
     r"$b_{\mathrm{dur}}$ :  doubling the duration adds $b_{\mathrm{dur}}\cdot\ln 2 \approx 0.69\,b_{\mathrm{dur}}$ "
     r"to the log-odds of a long choice",
     "Measured at a fixed previous choice. Higher = steeper psychometric curve = less sensory noise."),
    ("Repetition",
     r"$b_{\mathrm{prev}}$ :  odds of a long choice after a long vs after a short choice $= e^{\,b_{\mathrm{prev}}}$",
     "At the same duration. In long/short blocks the previous choice also tracks the block, so b_prev mixes choice "
     "repetition with block learning."),
    ("Model rows (below)",
     r"$\sigma(t)=\sqrt{w\,t^2+s_0^2}$ at $t$ = 0.5 s and 2.0 s;   $\alpha=\mathrm{sigmoid}(a)$",
     "Page-14 fitted values (sensory_actionHistory_lapse), mean ± SEM over the windows of each third; same numbers as "
     "the parameter pages. Fitted on each window's 9 training sessions (k…k+8), not on the test session shown."),
    ("Easy bins only (green)",
     r"same fit, trials of short bins 1–3 and long bins 2–4 only",
     "The bin of each category next to the boundary is dropped, so every third covers the same durations "
     "(MC16 test sessions 13–33 contain no near-boundary trials)."),
)


def formula_box(fig, formulas=FORMULAS, step=0.148) -> None:
    ax = fig.add_subplot(1, 1, 1)
    ax.axis("off")
    ax.text(0, 1.0, "How the figure is computed", fontsize=10.5, fontweight="bold", va="top",
            transform=ax.transAxes)
    for i, (title, formula, note) in enumerate(formulas):
        y = 0.86 - i * step
        ax.text(0.0, y, title, fontsize=8.5, fontweight="bold", va="top", transform=ax.transAxes)
        ax.text(0.14, y + 0.01, formula, fontsize=10, va="top", transform=ax.transAxes)
        ax.text(0.14, y - 0.075, note, fontsize=7.5, color="0.3", va="top", transform=ax.transAxes)


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=7)


# ---------------------------------------------------------------- page 2: same split as page 1, raw-analysis fit
# Page 2 = page 1 with a different fitted curve: the same trials (test sessions, long + short blocks), the
# same window thirds, the same previous-choice split and the same 4 + 4 session-balanced bin points. Through
# the points of each curve the raw-analysis function of Behavior_updated_protocol/plotter/licking.py
# (plot_pooled_psychometric_curve) is fitted, with a free lower asymptote added:
#   P(long) = g + (L - g) / (1 + exp(-k (t - x0))),  t = duration in s (linear)
# The raw code fixes g = 0 and L >= 0.5; then a curve that is already high at the shortest duration
# (MC16 after a long choice) can only be fitted by a jump at the left edge. Here g and L are free in
# [0, 1], so both ends can be flat and the rise sits where the data change (the middle zone).
# Least squares on the bin means (unweighted); k in [0, 10] (rising), x0 in [min, max] of the durations
# floored / ceiled to 0.05 s; start g = min, L = max of the points, k = 3, x0 = median bin centre.
RAW_BIN_WIDTH = 0.05  # only used for the x0 bounds, as in the raw code
RAW_K_LIMIT = 10.0
RAW_KEYS = ("long", "short")  # previous choice


def raw_logistic(x, g, L, k, x0):
    return g + (L - g) / (1 + np.exp(-k * (x - x0)))


RAW_X0_RANGE = (-3.0, 6.0)  # s; the centre may lie outside the tested durations (curve shifted far by history)


def raw_joint_fit(subsets: dict, centres: pd.Series) -> dict:
    """Both previous-choice curves of one third fitted together as ONE sigmoid shape -- shared k, g, L --
    shifted sideways by the previous choice (own x0 per curve). Same idea as page 1 (one b_dur, history
    shifts the curve), with lower / upper asymptotes. Least squares on the bin means."""
    from scipy.optimize import least_squares

    data = {}
    for key in RAW_KEYS:
        b = binned(subsets[key])
        data[key] = (centres.reindex(b.index).to_numpy(float), b["p"].to_numpy(float))
    if any(len(x) <= 2 for x, _ in data.values()):
        return {key: None for key in RAW_KEYS}
    lo, hi = RAW_X0_RANGE

    def residuals(theta):
        k, g, L, *x0 = theta
        return np.concatenate([raw_logistic(data[key][0], g, L, k, x0[i]) - data[key][1]
                               for i, key in enumerate(RAW_KEYS)])

    start = [3.0, 0.02, 0.98] + [float(np.median(data[key][0])) for key in RAW_KEYS]
    theta = least_squares(residuals, start, bounds=([0.0, 0.0, 0.0, lo, lo], [RAW_K_LIMIT, 1.0, 1.0, hi, hi])).x
    k, g, L, *x0 = theta
    return {key: {"g": g, "L": L, "k": k, "x0": x0[i], "lo": float(centres.min()) - 0.05,
                  "hi": float(centres.max()) + 0.05, "k_at_bound": bool(k >= RAW_K_LIMIT - 1e-3),
                  "x0_at_bound": bool(min(x0[i] - lo, hi - x0[i]) < 1e-3)}
            for i, key in enumerate(RAW_KEYS)}


def raw_panel(ax, trials: pd.DataFrame, centres: pd.Series, title: str) -> dict:
    """Page-1 points (same bins, same offsets) with the raw-analysis fit instead of the joining lines."""
    subsets = {"long": trials[trials["previous_long"].eq(1)], "short": trials[trials["previous_long"].eq(0)]}
    fits, lines = raw_joint_fit(subsets, centres), []
    for key, d in subsets.items():
        b = binned(d)
        x = centres.reindex(b.index).to_numpy() * {"long": 0.985, "short": 1.015}[key]
        ax.errorbar(x, b["p"], yerr=b["se"], fmt="o", ms=4, color=COLOR[key], capsize=0, lw=1,
                    zorder=3, mec="white", mew=0.4)
        fit = fits[key]
        if fit is None:
            lines.append(f"after {key}: no fit")
            continue
        t = np.linspace(fit["lo"], fit["hi"], 300)
        ax.plot(t, raw_logistic(t, fit["g"], fit["L"], fit["k"], fit["x0"]), color=COLOR[key], lw=1.6)
        flags = [name for name, hit in (("k", fit["k_at_bound"]), ("x0", fit["x0_at_bound"])) if hit]
        lines.append(f"after {key}: x0 = {fit['x0']:.2f} s"
                     + (f"  ({', '.join(flags)} at bound)" if flags else ""))
    if fits["long"] is not None:
        shared = fits["long"]
        lines.insert(0, f"shared: k = {shared['k']:.2f} /s, γ = {shared['g']:.2f}, L = {shared['L']:.2f}"
                     + ("  (k at bound)" if shared["k_at_bound"] else ""))
    ax.set_ylim(-0.02, 1.02)
    ax.axhline(0.5, color="0.8", lw=0.7, zorder=0)
    ax.set_xlim(centres.min() - 0.12, centres.max() + 0.12)  # linear duration axis (page 2 only)
    ax.set_title(title, fontsize=9, loc="left")
    ax.text(0.98, 0.62, "\n".join(lines), transform=ax.transAxes, ha="right", va="center", fontsize=6.3,
            color="0.2", linespacing=1.25, zorder=5,
            bbox=dict(facecolor="white", edgecolor="0.85", alpha=0.9, boxstyle="round,pad=0.3"))
    return fits


def raw_parameter_panels(ax_k, ax_shift, fits: dict) -> None:
    """k per third (after long / after short) and the curve shift x0(after short) - x0(after long).
    Hollow marker = a parameter stopped at its bound."""
    x = np.arange(len(THIRDS))
    f = [fits[t]["long"] for t in THIRDS]  # k is shared by both curves of a third
    k = np.array([g["k"] if g else np.nan for g in f])
    bound = np.array([bool(g and g["k_at_bound"]) for g in f])
    ax_k.plot(x, k, "-", color="#222222", lw=1.3)
    ax_k.scatter(x[~bound], k[~bound], color="#222222", s=28, zorder=3)
    ax_k.scatter(x[bound], k[bound], facecolors="white", edgecolors="#222222", s=28, zorder=3)
    ax_k.set_xticks(x, THIRDS)
    ax_k.set_ylabel("k  (1/s)", fontsize=7.5)
    ax_k.set_title("Fit: shared sensitivity k", fontsize=9, loc="left")
    shift, hollow = [], []
    for t in THIRDS:
        long_fit, short_fit = fits[t]["long"], fits[t]["short"]
        ok = long_fit is not None and short_fit is not None
        shift.append(short_fit["x0"] - long_fit["x0"] if ok else np.nan)
        hollow.append(bool(ok and (long_fit["x0_at_bound"] or short_fit["x0_at_bound"])))
    shift, hollow = np.array(shift), np.array(hollow)
    ax_shift.plot(x, shift, "-", color="#222222", lw=1.3)
    ax_shift.scatter(x[~hollow], shift[~hollow], color="#222222", s=28, zorder=3)
    ax_shift.scatter(x[hollow], shift[hollow], facecolors="white", edgecolors="#222222", s=28, zorder=3)
    ax_shift.axhline(0, color="0.7", lw=0.8)
    ax_shift.set_xticks(x, THIRDS)
    ax_shift.set_ylabel("x0(after short) − x0(after long)  (s)", fontsize=7.5)
    ax_shift.set_title("Fit: curve shift by previous choice", fontsize=9, loc="left")


RAW_FORMULAS = (
    ("Fit",
     r"$P(\mathrm{long}) = \gamma + \frac{L-\gamma}{1+e^{-k\,(t-x_0)}}$,   $t$ = duration (s, linear)",
     "Raw-analysis logistic plus a lower asymptote γ. Per third, both curves share one shape (k, γ, L); the previous "
     "choice only shifts it (own x0), as on page 1. k in [0, 10]; x0 may lie outside the tested durations."),
    ("Points",
     r"exactly page 1:  $\hat{P}_b = \frac{1}{S_b}\,\Sigma_s\, n^{\mathrm{long}}_{b,s}\,/\,n_{b,s}$,   "
     r"error bar = SEM over sessions",
     "Same trials (test sessions, long + short blocks), thirds, previous-choice split and 4 + 4 bins as page 1; "
     "only the curve through the points differs. The fit uses these 8 bin means."),
    ("Sensitivity",
     r"$k$ :  slope of the curve at $x_0$ is $(L-\gamma)\,k/4$ per second",
     "Higher k = steeper curve. Shared because a curve that is flat within each category (MC16 after a long "
     "choice) cannot fix its own steepness: there are no durations between the categories."),
    ("Curve shift",
     r"$\Delta x_0 = x_0^{\,\mathrm{after\ short}} - x_0^{\,\mathrm{after\ long}}$  (s)",
     "How far the after-short curve sits to the right of the after-long curve: the raw-fit counterpart of b_prev "
     "on page 1 (in seconds, not log-odds)."),
    ("Model rows (below)",
     r"$\sigma(t)=\sqrt{w\,t^2+s_0^2}$ at $t$ = 0.5 s and 2.0 s;   $\alpha=\mathrm{sigmoid}(a)$",
     "Identical to page 1: page-14 fitted values, mean ± SEM over the windows of each third."),
)


def raw_page(mice) -> plt.Figure:
    figure = plt.figure(figsize=(17, 5.2 * len(mice) + 4.6), layout="constrained")
    rows = figure.subfigures(len(mice) + 2, 1, height_ratios=[0.55] + [5.2] * len(mice) + [3.3])
    summary = []
    for row, mouse in zip(rows[1:-1], mice):
        trials = load_test_trials(mouse)
        centres = trials.attrs["bin_centre"]
        grid = row.add_gridspec(1, 5, width_ratios=(1, 1, 1, 0.85, 0.85))
        fits = {}
        for k, third in enumerate(THIRDS):
            ax = row.add_subplot(grid[0, k])
            d = trials[trials["third"].eq(third)]
            w = trials.attrs["third_windows"][third]
            sessions = sorted(d["chronological_rank"].unique())
            fits[third] = raw_panel(ax, d, centres, f"{third}: windows {w[0]}–{w[-1]}\n= test sessions "
                                                    f"{sessions[0]}–{sessions[-1]} ({len(sessions)} sessions, "
                                                    "each once)")
            ax.set_xlabel("stimulus duration (s)", fontsize=7.5)
            if k == 0:
                ax.set_ylabel(f"{mouse}\nP(choose long)", fontsize=9)
            else:
                ax.tick_params(labelleft=False)
            _style(ax)
            for key in RAW_KEYS:
                f = fits[third][key]
                summary.append({"subject": mouse, "third": third, "after": key,
                                **({n: f[n] for n in ("k", "x0", "g", "L", "k_at_bound", "x0_at_bound")} if f else {})})
        left, right = grid[0, 3].subgridspec(2, 1, hspace=0.08), grid[0, 4].subgridspec(2, 1, hspace=0.08)
        ax_k, ax_shift = row.add_subplot(left[0]), row.add_subplot(right[0])
        ax_noise, ax_alpha = row.add_subplot(left[1]), row.add_subplot(right[1])
        raw_parameter_panels(ax_k, ax_shift, fits)
        wide = model_parameters(mouse, trials.attrs["n_windows"])
        model_panel(ax_noise, wide, ("sigma_0.5", "sigma_2.0"), NOISE_COLOR, NOISE_LABEL,
                    "model noise SD (s)", "Page-14 model: σ(t) = √(w·t² + s0²)")
        model_panel(ax_alpha, wide, ("alpha",), {"alpha": "#222222"}, {"alpha": "α"},
                    "α = sigmoid(a)", "Page-14 model: action learning rate α")
        for ax in (ax_k, ax_shift, ax_noise, ax_alpha):
            _style(ax)
        row.suptitle(f"{mouse}: {trials.attrs['n_windows']} windows (one held-out test session each)",
                     fontsize=10, x=0.01, ha="left", fontweight="bold")
    header = rows[0]
    header.text(0.5, 0.72, "Page 2 — same split as page 1; one logistic shape per third, shifted by the previous choice: "
                "γ + (L − γ) / (1 + exp(−k·(t − x0)))", ha="center", fontsize=12, fontweight="bold")
    handles = [Line2D([], [], color=COLOR[k], marker="o", lw=1.4, label=LABEL[k]) for k in RAW_KEYS]
    handles.append(Line2D([], [], ls="", label="long + short blocks only (neutral excluded); "
                          "4 short + 4 long bins; mean ± SEM over sessions; bins with < 3 sessions omitted"))
    header.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8)
    formula_box(rows[-1], RAW_FORMULAS, step=0.175)
    figure.raw_summary = pd.DataFrame(summary)
    return figure


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mice", nargs="+", default=list(DEFAULT_MICE))
    mice = parser.parse_args().mice
    OUT.mkdir(parents=True, exist_ok=True)
    figure = plt.figure(figsize=(17, 5.2 * len(mice) + 4.8), layout="constrained")
    rows = figure.subfigures(len(mice) + 2, 1, height_ratios=[0.55] + [5.2] * len(mice) + [3.5])
    summary = []
    for row, mouse in zip(rows[1:-1], mice):
        trials = load_test_trials(mouse)
        centres = trials.attrs["bin_centre"]
        grid = row.add_gridspec(1, 5, width_ratios=(1, 1, 1, 0.85, 0.85))
        fits = {"all": {}, "easy": {}}
        for k, third in enumerate(THIRDS):
            ax = row.add_subplot(grid[0, k])
            d = trials[trials["third"].eq(third)]
            w = trials.attrs["third_windows"][third]
            sessions = sorted(d["chronological_rank"].unique())
            if sessions != [p + TEST_RANK_OFFSET for p in w]:
                raise ValueError(f"{mouse} {third}: test sessions {sessions} do not match windows {w}")
            psychometric_panel(ax, d, centres, f"{third}: windows {w[0]}–{w[-1]}\n= test sessions "
                                               f"{sessions[0]}–{sessions[-1]} ({len(sessions)} sessions, each once)")
            ax.set_xlabel("stimulus duration (s, log axis)", fontsize=7.5)
            if k == 0:
                ax.set_ylabel(f"{mouse}\nP(choose long)", fontsize=9)
            else:
                ax.tick_params(labelleft=False)
            _style(ax)
            easy = d[d["bin_order"].isin(EASY_BINS)]
            fits["all"][third], fits["easy"][third] = logistic(d), logistic(easy)
            summary.append({"subject": mouse, "third": third, "n_trials": len(d), "n_easy": len(easy),
                            "b_dur": fits["all"][third]["log_duration"][0],
                            "b_dur_easy": fits["easy"][third]["log_duration"][0],
                            "b_prev": fits["all"][third]["previous_long"][0],
                            "b_prev_easy": fits["easy"][third]["previous_long"][0]})
        left, right = grid[0, 3].subgridspec(2, 1, hspace=0.08), grid[0, 4].subgridspec(2, 1, hspace=0.08)
        ax_slope, ax_shift = row.add_subplot(left[0]), row.add_subplot(right[0])
        ax_noise, ax_alpha = row.add_subplot(left[1]), row.add_subplot(right[1])
        coefficient_panel(ax_slope, ax_shift, fits)
        wide = model_parameters(mouse, trials.attrs["n_windows"])
        model_panel(ax_noise, wide, ("sigma_0.5", "sigma_2.0"), NOISE_COLOR, NOISE_LABEL,
                    "model noise SD (s)", "Page-14 model: σ(t) = √(w·t² + s0²)")
        model_panel(ax_alpha, wide, ("alpha",), {"alpha": "#222222"}, {"alpha": "α"},
                    "α = sigmoid(a)", "Page-14 model: action learning rate α")
        for ax in (ax_slope, ax_shift, ax_noise, ax_alpha):
            _style(ax)
        for ax in (ax_slope, ax_shift):
            ax.set_xlabel("")
        row.suptitle(f"{mouse}: {trials.attrs['n_windows']} windows (one held-out test session each)",
                     fontsize=10, x=0.01, ha="left", fontweight="bold")
    header = rows[0]
    header.text(0.5, 0.72, "Psychometric curve split by the previous choice — raw check of sensory noise vs action "
                "history (page 14: sensory_actionHistory_lapse)", ha="center", fontsize=12, fontweight="bold")
    handles = [Line2D([], [], color=COLOR[k], marker="o", lw=1.4, label=LABEL[k]) for k in COLOR]
    handles.append(Line2D([], [], ls="", label="long + short blocks only (neutral excluded); "
                          "4 short + 4 long bins; mean ± SEM over sessions; bins with < 3 sessions omitted"))
    header.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8)
    formula_box(rows[-1])
    page2 = raw_page(mice)
    with PdfPages(OUT / PDF_NAME) as pdf:
        pdf.savefig(figure)
        pdf.savefig(page2)
    plt.close(figure)
    plt.close(page2)
    print(pd.DataFrame(summary).round(3).to_string(index=False))
    print(page2.raw_summary.round(3).to_string(index=False))
    print(OUT / PDF_NAME)


if __name__ == "__main__":
    main()
