"""Pairwise co-variation of fitted parameters across sliding windows (one section per model page).

Used by pooled_parameter_pages.py; adds, under the existing per-parameter rows:

  A. Correlation matrices: one per subject and one pooled. Upper triangle = Spearman rho of the
     parameter LEVELS across windows ("is A high when B is high?"); lower triangle = Spearman rho of
     the window-to-window CHANGES ("when A goes up, does B go up?"). Pooled = mean of the subject
     rhos (each subject one vote) with the number of subjects agreeing in sign.
  B. Pair detail, for the pairs listed on the page, two rows each:
       1. both parameters over the windows (z-scored within subject), with level rho;
       2. change of A vs change of B between consecutive windows (native units), with the
          number of steps moving in the same / opposite direction;
     last column pooled over subjects.

Rules (stated on the page):
  * fitted parameters only (derived rows are functions of them); alpha/eta/hazard on probability scale;
  * windows of an inactive M5 component (mixture weight <= 1e-12) are excluded for its parameters;
  * a step counts as a move only if |change| > 1 % of that subject's range of the parameter;
  * structural pairs (two mixture weights: they share the sum-to-one constraint) are greyed and
    never selected for detail;
  * hollow markers = windows whose fit is flagged not converged; they are kept.
Descriptive only: consecutive windows share 8 of 9 training sessions, so neighbouring estimates are
not independent, and a correlation can come from a fitting trade-off between the two parameters.
"""
from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy.stats import spearmanr

MIN_POINTS = 8          # minimum windows (or steps) for a rho
MOVE_TOL = 0.01         # a step moves if |change| > 1 % of the subject's range of the parameter
N_DETAIL = 4            # pairs shown in detail per model
PINNED = [("ell_short", "ell_long")]
PAIRS_CSV_NAME = "model_parameters_20models_pair_correlations.csv"  # named in the footnote; callers may override
CMAP = "RdBu_r"
INK = "#1b1b1b"
SAME_C, OPPOSITE_C, FLAT_C = "#3b6ea5", "#d0782a", "#c9c9c9"
SHORT = {
    "ell_short": "ell_short", "ell_long": "ell_long", "alpha_action": "α_action", "alpha_wsls": "α_wsls",
    "weight_action": "w_action", "weight_wsls": "w_wsls", "weight_dynamic": "w_dynamic", "alpha": "α",
    "eta": "η", "delta0": "δ0",
}


def short(name):
    return SHORT.get(name, name)


def structural(a, b):
    return a.startswith("weight_") and b.startswith("weight_")


def _rho(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < MIN_POINTS or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return np.nan, int(ok.sum())
    return float(spearmanr(x[ok], y[ok])[0]), int(ok.sum())


def _direction(v, tol):
    return np.where(v > tol, 1, np.where(v < -tol, -1, 0))


def subject_table(frame: pd.DataFrame, mouse: str, names: list[str]) -> pd.DataFrame:
    """Windows x parameters for one subject (inactive values = NaN), plus 'converged'."""
    d = frame[frame["subject"].eq(mouse) & frame["parameter"].isin(names)]
    values = d.assign(value=np.where(d["active"], d["value"], np.nan))
    wide = values.pivot_table(index="window_id", columns="parameter", values="value", dropna=False).sort_index()
    wide = wide.reindex(columns=names)
    conv = d.groupby("window_id")["converged"].first().reindex(wide.index)
    return wide.assign(converged=conv.to_numpy(bool))


def pair_stats(frame: pd.DataFrame, names: list[str], mice) -> pd.DataFrame:
    rows = []
    for mouse in mice:
        wide = subject_table(frame, mouse, names)
        if not len(wide):
            continue
        steps = wide[names].diff().iloc[1:]
        tol = {n: MOVE_TOL * (np.nanmax(wide[n]) - np.nanmin(wide[n])) if wide[n].notna().any() else np.nan
               for n in names}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                level, n_level = _rho(wide[a].to_numpy(float), wide[b].to_numpy(float))
                change, n_change = _rho(steps[a].to_numpy(float), steps[b].to_numpy(float))
                ok = steps[a].notna() & steps[b].notna()
                da = _direction(steps.loc[ok, a].to_numpy(float), tol[a])
                db = _direction(steps.loc[ok, b].to_numpy(float), tol[b])
                rows.append(dict(subject=mouse, a=a, b=b, structural=structural(a, b),
                                 rho_level=level, n_windows=n_level, rho_change=change, n_steps=n_change,
                                 same=int(((da * db) > 0).sum()), opposite=int(((da * db) < 0).sum()),
                                 flat=int(((da * db) == 0).sum())))
    return pd.DataFrame(rows)


def pooled(stats: pd.DataFrame) -> pd.DataFrame:
    def summarise(g):
        out = {}
        for kind in ("level", "change"):
            r = g[f"rho_{kind}"].dropna()
            out[f"rho_{kind}"] = r.mean() if len(r) else np.nan
            out[f"n_subjects_{kind}"] = len(r)
            out[f"agree_{kind}"] = int(max((r > 0).sum(), (r < 0).sum())) if len(r) else 0
        moving = g["same"] + g["opposite"]
        share = (g["opposite"] / moving.where(moving > 0)).dropna()
        out["opposite_share"] = share.mean() if len(share) else np.nan
        out["structural"] = bool(g["structural"].iloc[0])
        return pd.Series(out)
    return stats.groupby(["a", "b"], sort=False).apply(summarise, include_groups=False).reset_index()


def detail_pairs(pool: pd.DataFrame) -> list[tuple[str, str]]:
    free = pool[~pool["structural"]].copy()
    chosen = [p for p in PINNED if ((free["a"] == p[0]) & (free["b"] == p[1])).any()]
    free["key"] = free["rho_level"].abs().fillna(-1)
    for a, b in free.sort_values("key", ascending=False)[["a", "b"]].itertuples(index=False):
        if len(chosen) >= N_DETAIL:
            break
        if (a, b) not in chosen:
            chosen.append((a, b))
    return chosen


# ---------------------------------------------------------------- drawing
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(False)
    ax.tick_params(labelsize=7)


def _matrix(ax, names, lookup, title, numbers, agree=None):
    n = len(names)
    m = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            a, b = (names[i], names[j]) if i < j else (names[j], names[i])
            r = lookup.get((a, b))
            if r is not None:
                m[i, j] = r["rho_level"] if i < j else r["rho_change"]
    image = ax.imshow(m, cmap=CMAP, norm=TwoSlopeNorm(0, -1, 1), interpolation="nearest")
    for i in range(n):
        ax.add_patch(Rectangle((i - .5, i - .5), 1, 1, color="white", ec="0.85", lw=.4))
        for j in range(n):
            if i == j:
                continue
            a, b = (names[i], names[j]) if i < j else (names[j], names[i])
            if structural(a, b):
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor="#e6e6e6", edgecolor="0.7", hatch="////",
                                       lw=0))
                continue
            if not np.isfinite(m[i, j]):
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor="#f4f4f4", edgecolor="none"))
                ax.text(j, i, "–", ha="center", va="center", fontsize=6, color="0.6")
                continue
            if numbers:
                text = f"{m[i, j]:+.2f}".replace("0.", ".")
                if agree is not None:
                    key = "agree_level" if i < j else "agree_change"
                    nkey = "n_subjects_level" if i < j else "n_subjects_change"
                    text += f"\n{int(lookup[(a, b)][key])}/{int(lookup[(a, b)][nkey])}"
                ax.text(j, i, text, ha="center", va="center", fontsize=numbers,
                        color="white" if abs(m[i, j]) > .6 else INK, linespacing=.95)
    ax.plot([-.5, n - .5], [-.5, n - .5], color="0.55", lw=.8)
    labels = [short(x) for x in names]
    ax.set_xticks(range(n), labels, rotation=55, ha="right", fontsize=6.5 if n > 8 else 7.5)
    ax.set_yticks(range(n), labels, fontsize=6.5 if n > 8 else 7.5)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title, fontsize=8.5, loc="left")
    return image


def _zscore(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() < 2 or np.nanstd(v) == 0:
        return v * np.nan
    return (v - np.nanmean(v)) / np.nanstd(v)


def draw_section(fig, frame, names, mice, style, pooled_color, model_label):
    """Fill subfigure `fig` with the co-variation section; returns (stats, pool, pairs)."""
    stats = pair_stats(frame, names, mice)
    pool = pooled(stats)
    pairs = detail_pairs(pool)
    lookup_pool = {(r.a, r.b): r._asdict() for r in pool.itertuples(index=False)}
    n = len(names)
    n_mice = len(mice)  # one column per subject, then the pooled column
    heights = list(section_heights(n, len(pairs)))
    grid = fig.add_gridspec(len(heights), n_mice + 1, height_ratios=heights,
                            width_ratios=(1,) * n_mice + (1.15,))
    fig.suptitle(f"Parameter co-variation across windows  —  {model_label}", fontsize=12, fontweight="bold",
                 x=.01, ha="left")

    # A. matrices: subjects then pooled (with sign agreement)
    for k, mouse in enumerate(mice):
        ax = fig.add_subplot(grid[0, k])
        s = stats[stats["subject"].eq(mouse)]
        lookup = {(r.a, r.b): r._asdict() for r in s.itertuples(index=False)}
        _matrix(ax, names, lookup, f"{mouse}", numbers=6 if n <= 6 else (4.6 if n <= 9 else 0))
        ax.title.set_color(style[mouse]["color"])
    ax = fig.add_subplot(grid[1, 0:n_mice - 1])
    image = _matrix(ax, names, lookup_pool, "Pooled over subjects: mean of the subject ρ; second line = subjects "
                    "with that sign / subjects with a ρ", numbers=7.5 if n <= 6 else (6.2 if n <= 9 else 5.4), agree=True)
    bar = fig.colorbar(image, cax=ax.inset_axes([1.03, .1, .025, .8]))
    bar.set_label("Spearman ρ", fontsize=7.5)
    bar.ax.tick_params(labelsize=7)
    note = fig.add_subplot(grid[1, n_mice - 1:n_mice + 1])
    note.axis("off")
    note.text(0, .95, "How to read the matrices", fontsize=10, fontweight="bold", va="top")
    note.text(0, .82,
              "Upper triangle (above the diagonal) — LEVELS:\n"
              "   is A high in the windows where B is high?\n"
              "   ρ > 0 (red): high together;  ρ < 0 (blue): one high, other low.\n\n"
              "Lower triangle (below the diagonal) — CHANGES:\n"
              "   from one window to the next, when A goes up does B go up?\n"
              "   ρ < 0 (blue): they move in opposite directions.\n\n"
              "Levels can agree just because both drift over training;\n"
              "changes show step-by-step coupling.\n\n"
              f"“{n_mice - 1}/{n_mice}” = {n_mice - 1} of the {n_mice} subjects have the pooled sign.\n"
              "–  = fewer than 8 usable windows (e.g. inactive component).\n"
              "Hatched = two mixture weights (sum to 1): forced, not shown in detail.",
              fontsize=8, va="top", linespacing=1.35)

    # B. pair detail
    for p, (a, b) in enumerate(pairs):
        top, low = 2 + 2 * p, 3 + 2 * p
        s_pair = stats[(stats["a"] == a) & (stats["b"] == b)].set_index("subject")
        for k, mouse in enumerate(mice):
            color = style[mouse]["color"]
            wide = subject_table(frame, mouse, names)
            x = wide.index.to_numpy(float)
            conv = wide["converged"].to_numpy(bool)
            ax = fig.add_subplot(grid[top, k])
            for name, c, ls in ((a, INK, "-"), (b, color, "--")):
                z = _zscore(wide[name])
                ax.plot(x, z, color=c, ls=ls, lw=1.2)
                ax.scatter(x[conv], z[conv], s=10, color=c, zorder=3, linewidths=0)
                ax.scatter(x[~conv], z[~conv], s=12, facecolors="white", edgecolors=c, linewidths=.8, zorder=3)
            r = s_pair.loc[mouse] if mouse in s_pair.index else None
            if r is not None:
                ax.set_title(f"{mouse}: levels ρ = {r.rho_level:+.2f}  (n = {r.n_windows})", fontsize=7.5, loc="left",
                             color=color)
            ax.set_xlabel("window (chronological)", fontsize=6.5)
            if k == 0:
                ax.set_ylabel(f"{short(a)} (solid)\n{short(b)} (dashed)\nz within subject", fontsize=7)
            _style(ax)

            ax = fig.add_subplot(grid[low, k])
            steps = wide[[a, b]].diff().iloc[1:]
            sconv = (conv[1:] & conv[:-1])
            ok = steps[a].notna().to_numpy() & steps[b].notna().to_numpy()
            dx, dy = steps[a].to_numpy(float), steps[b].to_numpy(float)
            ax.axhline(0, color="0.6", lw=.7)
            ax.axvline(0, color="0.6", lw=.7)
            ax.scatter(dx[ok & sconv], dy[ok & sconv], s=13, color=color, marker=style[mouse]["marker"], linewidths=0)
            ax.scatter(dx[ok & ~sconv], dy[ok & ~sconv], s=14, facecolors="white", edgecolors=color,
                       marker=style[mouse]["marker"], linewidths=.8)
            if r is not None:
                moving = r.same + r.opposite
                ax.set_title(f"changes ρ = {r.rho_change:+.2f};  opposite {r.opposite}/{moving}, same {r.same}/{moving}",
                             fontsize=7, loc="left", color=color)
            ax.set_xlabel(f"Δ {short(a)}  (next − previous window)", fontsize=6.5)
            if k == 0:
                ax.set_ylabel(f"Δ {short(b)}", fontsize=7)
            _style(ax)
            ax.ticklabel_format(style="sci", scilimits=(-3, 3), axis="both")
            ax.xaxis.get_offset_text().set_fontsize(6)
            ax.yaxis.get_offset_text().set_fontsize(6)

        # pooled column: rho per subject (levels / changes) and direction shares
        pr = lookup_pool[(a, b)]
        ax = fig.add_subplot(grid[top, n_mice])
        for j, kind in enumerate(("level", "change")):
            for i, mouse in enumerate(mice):
                if mouse in s_pair.index and np.isfinite(s_pair.loc[mouse, f"rho_{kind}"]):
                    ax.scatter(j + (i - (n_mice - 1) / 2) * .09, s_pair.loc[mouse, f"rho_{kind}"], color=style[mouse]["color"],
                               marker=style[mouse]["marker"], s=22, zorder=3, linewidths=0)
            if np.isfinite(pr[f"rho_{kind}"]):
                ax.plot([j - .25, j + .25], [pr[f"rho_{kind}"]] * 2, color=pooled_color, lw=2.4)
                ax.text(j + .3, pr[f"rho_{kind}"], f"{pr[f'rho_{kind}']:+.2f}\n{pr[f'agree_{kind}']}/"
                        f"{pr[f'n_subjects_{kind}']} same sign", fontsize=6.5, va="center")
        ax.axhline(0, color="0.6", lw=.7)
        ax.set_xticks([0, 1], ["levels", "changes"], fontsize=7.5)
        ax.set_xlim(-.45, 1.9)
        ax.set_ylim(-1.05, 1.05)
        ax.set_ylabel("Spearman ρ", fontsize=7)
        ax.set_title(f"Pooled: {short(a)} vs {short(b)}  (bar = mean of subjects)", fontsize=7.5, loc="left")
        _style(ax)

        ax = fig.add_subplot(grid[low, n_mice])
        labels = list(mice) + ["Pooled"]
        shares = []
        for mouse in mice:
            if mouse in s_pair.index:
                r = s_pair.loc[mouse]
                total = r.same + r.opposite + r.flat
                shares.append((r.same / total, r.opposite / total, r.flat / total) if total else (np.nan,) * 3)
            else:
                shares.append((np.nan,) * 3)
        shares.append(tuple(np.nanmean([s[i] for s in shares]) for i in range(3)))
        y = np.arange(len(labels))[::-1]
        left = np.zeros(len(labels))
        for i, (c, lab) in enumerate(((SAME_C, "same direction"), (OPPOSITE_C, "opposite direction"),
                                      (FLAT_C, "either did not move"))):
            w = np.array([s[i] for s in shares])
            ax.barh(y, w, left=left, color=c, height=.7, label=lab)
            for yy, ll, ww in zip(y, left, w):
                if np.isfinite(ww) and ww >= .1:
                    ax.text(ll + ww / 2, yy, f"{100 * ww:.0f}%", ha="center", va="center", fontsize=6,
                            color="white" if c != FLAT_C else INK)
            left = left + np.nan_to_num(w)
        ax.set_yticks(y, labels, fontsize=7)
        ax.set_xlim(0, 1)
        ax.set_xlabel("share of window-to-window steps", fontsize=6.5)
        ax.set_title("Direction of steps (pooled = mean of subjects)", fontsize=7.5, loc="left")
        if p == 0:
            ax.legend(fontsize=6, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.3), ncol=3,
                      handlelength=1)
        _style(ax)

    handles = [Line2D([], [], color=INK, marker="o", ls="", ms=4, label="fit converged"),
               Line2D([], [], color=INK, marker="o", mfc="white", ls="", ms=4, label="fit flagged not converged (kept)"),
               Patch(facecolor="#e6e6e6", edgecolor="0.7", hatch="////", label="structural pair (mixture weights sum to 1)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=7.5)
    shown = "; ".join(f"{short(a)}–{short(b)}" for a, b in pairs) or "none (fewer than two free parameters)"
    foot = fig.add_subplot(grid[-1, :])
    foot.axis("off")
    foot.text(0, 1, "\n".join(textwrap.fill(line, 210) for line in (
             f"Detail pairs: ell_short–ell_long when present, then the largest |pooled level ρ| (up to {N_DETAIL}): {shown}. "
             f"All pairs are in the matrices and in {PAIRS_CSV_NAME}.\n"
             "Matrices: upper triangle = Spearman ρ of the levels across windows; lower = ρ of the window-to-window changes; "
             f"ρ needs ≥ {MIN_POINTS} windows. A step moves if |change| > {100 * MOVE_TOL:.0f} % of the subject's range. "
             "Inactive-component windows (weight = 0) are excluded for that component's parameters.\n"
             "Descriptive only: consecutive windows share 8 of 9 training sessions, and two parameters that can trade off "
             "in the fit can correlate without any change in behaviour.").split("\n")),
             fontsize=7.5, color="0.3", va="top", transform=foot.transAxes)
    return stats, pool, pairs


def section_heights(n_parameters, n_pairs):
    """Row heights (inches) of the section: subject matrices, pooled matrix, 2 rows per pair, footnote."""
    return ((max(2.6, .2 * n_parameters + 1.2), max(3.4, .42 * n_parameters + 1.4)) + (2.15, 2.15) * n_pairs + (.75,))
