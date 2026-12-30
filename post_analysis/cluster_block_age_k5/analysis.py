"""Block-age (pages 3/4 of the C3 report) for all five frozen Ward K5 clusters,
pooled across mice, split into All / Short / Long biased blocks.

Reuses the audited history construction, penalized logistic fit and
moving-block bootstrap of ``post_analysis.cluster3_block_age`` unchanged.
Differences from that report (by request):
  * every K5 cluster, not only C3;
  * mice pooled: age terms are NOT mouse-specific; sessions are equally
    weighted within a cluster (no equal-mouse step);
  * windows: early = block trials 5-8 (trials 1-4 are always common and carry
    the previous block), reference = 9-15 (settled), late = last 5 trials of
    each complete block (end-aligned); stimulus composition balanced; a scan
    over late-window sizes 1-7 is reported in full;
  * window terms are split by current block direction (S = short-common block,
    L = long-common block) so Short/Long contrasts come from one fit.
Run: ``python -m post_analysis.cluster_block_age_k5``.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from post_analysis.cluster3_block_age import analysis as c3

CLUSTER_ROOT = c3.CLUSTER_ROOT
RAW_ROOT = c3.RAW_ROOT
OUT = CLUSTER_ROOT / "10_all_clusters_block_age_and_sequences"
SEQ = CLUSTER_ROOT / "04_clusters_K5/sequence_performance"
PHASES = ("Early 5-8", "Ref 9-15", "Last 5")
DIRECTIONS = {"All": ("S", "L"), "Short": ("S",), "Long": ("L",)}
SEED = c3.SEED


def load_cluster(cluster, raw_cache):
    """Rejoin every session of one K5 cluster to the original raw CSVs.

    Same checks as the C3 loader, generalized to any mouse composition.
    """
    labels = pd.read_csv(CLUSTER_ROOT / "selected_session_clusters.csv").query("K == 5 and cluster_label == @cluster").copy()
    t = pd.read_csv(CLUSTER_ROOT / "06_audit/reaction_time_trials.csv")
    t = t[t.session_id.isin(labels.session_id)].copy()
    for col in ["model_evaluated", "choice_eligible", "is_rare"]:
        t[col] = c3.bool_column(t[col])
    if not t.split_role.eq("test").all():
        raise ValueError("Only held-out sessions expected")
    chunks, audit = [], []
    for mouse, frame in t.groupby("subject", sort=True):
        raw = raw_cache[mouse]
        for sid, g in frame.groupby("session_id", sort=True):
            g = g.sort_values("source_trial_index").reset_index(drop=True)
            if not np.array_equal(g.source_trial_index, np.arange(len(g))):
                raise ValueError(f"Incomplete timeline: {sid}")
            date = int(sid.rsplit("_", 2)[-2])
            r = raw[raw.session_date.eq(date)].sort_values("source_trial_index").reset_index(drop=True)
            if len(r) != len(g):
                raise ValueError(f"Raw trial population mismatch: {sid}")
            np.testing.assert_allclose(g.duration_s, r.trial_isi, atol=1e-10, rtol=0)
            for a, b in [(g.category_long, r.trial_type - 1), (g.true_block, r.block_type.map({0: "N", 1: "S", 2: "L"})), (g.warm_up, r.warm_up), (g.outcome, r.outcome)]:
                if not np.array_equal(a.to_numpy(), b.to_numpy()):
                    raise ValueError(f"Raw field mismatch: {sid}")
            valid = g.choice_eligible
            contingency = r.Contingency_idx.unique()
            if len(contingency) != 1:
                raise ValueError(f"Mixed contingency within session: {sid}")
            # Long/Left (2) or Long/Right (1): choice_long derived accordingly.
            long_side = "Left" if contingency[0] == 2 else "Right"
            raw_choice = (r.lick_side == long_side).astype(float).where(r.lick_side.isin(["Left", "Right"]))
            np.testing.assert_array_equal(g.loc[valid, "choice_long"], raw_choice.loc[valid])
            g["session_idx"] = r.session_idx.to_numpy()
            chunks.append(g)
            audit.append(dict(cluster=cluster, subject=mouse, session_id=sid, n_raw=len(r), n_valid=int(valid.sum()), contingency=int(contingency[0]), opto_trials=int(r.opto_tag.ne(0).sum()), jitter_trials=int(r.jitter_flag.ne(0).sum()), anti_bias_trials=int(r.Anti_bias.ne(0).sum())))
    if len(audit) != len(labels):
        raise ValueError(f"Cluster {cluster}: not every labelled session was verified")
    return pd.concat(chunks, ignore_index=True), pd.DataFrame(audit)


EARLY = (5, 8)    # rare stimuli first possible at 5; still settling into the block
MID = (9, 15)     # reference: opposite-side rate on common trials has plateaued
LAST = 5          # last 5 trials of each complete block (end-aligned)
SCAN_W = range(1, 8)


def add_windows(full):
    """Start-aligned early (5-8) and reference (9-15) windows, end-aligned
    last-5 window. Only complete blocks (known end); blocks are 22-28 trials,
    so the last 5 always start after trial 15."""
    f = full.copy()
    f["from_end"] = f.observed_block_length - f.block_age + 1
    f["phase"] = np.select([f.block_age.between(*EARLY), f.block_age.between(*MID), f.from_end.le(LAST)], list(PHASES), default="outside")
    biased = f.true_block.isin(["S", "L"])
    f["eligible"] = f.choice_eligible & f.correct.notna() & f.warm_up.eq(0) & biased & f.complete_block & f.phase.ne("outside")
    e = f[f.eligible]
    if (e.observed_block_length - max(LAST, max(SCAN_W)) < MID[1]).any():
        raise ValueError("Reference and late windows overlap in a short block")
    return f


@dataclass
class Design:
    X: np.ndarray
    names: list
    penalty: np.ndarray
    scale: np.ndarray
    age_indices: list
    data: pd.DataFrame
    mode: str


def age_columns(d, mode, override=None):
    phase = d.phase.to_numpy() if override is None else np.full(len(d), override)
    terms = [("late", (phase == PHASES[2]).astype(float))]
    if mode == "three_phase":
        terms = [("middle", (phase == PHASES[1]).astype(float))] + terms
    cols, names = [], []
    for direction in ["S", "L"]:
        for rare in [False, True]:
            mask = (d.true_block.eq(direction) & d.is_rare.eq(rare)).to_numpy(float)
            for term, value in terms:
                cols.append(value * mask)
                names.append(f"window:{direction}:{'rare' if rare else 'common'}:{term}")
    return np.column_stack(cols), names


def build_design(d, mode="binary", ridge=.5, lags=5):
    """Same nuisance model as the C3 primary spec; pooled-mouse window terms."""
    cols = [np.ones(len(d))]; names = ["intercept"]; pen = [0.]; sc = [False]

    def add(name, v, p=ridge, s=False):
        names.append(name); cols.append(np.asarray(v, float)); pen.append(p); sc.append(s)

    cells = d.true_block + ":" + d.duration_key.map(lambda v: f"{v:.3f}")
    for cell in sorted(cells.unique())[1:]:
        add("stimulus:" + cell, cells.eq(cell))
    side = np.where(d.true_block.eq("S"), 1., -1.)
    for s in sorted(d.session_id.unique())[1:]:
        add("session:" + s, d.session_id.eq(s), 0.)
        add("session_side:" + s, d.session_id.eq(s) * side, 0.)
    for lag in range(1, lags + 1):
        for kind in ["action", "wsls", "reward", "missing"]:
            add(f"{kind}_lag{lag}", d[f"{kind}_lag{lag}"], s=True)
    for kind in ["action", "wsls", "missing"]:
        add(f"{kind}_tail_slow", d[f"{kind}_tail_slow"], s=True)
    for name in ["session_progress", "session_progress_squared", "biased_block_order"]:
        add(name, d[name], s=True)
    age, age_names = age_columns(d, mode)
    idx = list(range(len(names), len(names) + len(age_names)))
    for i, n in enumerate(age_names):
        add(n, age[:, i])
    X = np.column_stack(cols)
    if not np.isfinite(X).all():
        raise ValueError("Nonfinite design")
    return Design(X, names, np.asarray(pen), np.asarray(sc), idx, d, mode)


def balance_weights(d, phases):
    """Matched-stimulus balancing across windows.

    Cell = session x block direction x exact duration (this also fixes
    common/rare status). A cell counts only if every window has it; it then
    contributes min(count) trials' worth of mass to EACH window, spread over
    that window's trials. Early and late therefore get identical rare/common
    composition and stimulus difficulty, regardless of how many rares each
    window happened to contain.
    """
    keys = ["session_id", "true_block", "duration_key"]
    c = d.groupby(keys + ["phase"]).size().unstack("phase", fill_value=0).reindex(columns=list(phases), fill_value=0)
    m = c.min(axis=1)
    cell = pd.MultiIndex.from_frame(d[keys])
    size = d.groupby(keys + ["phase"]).phase.transform("size").to_numpy(float)
    w = m.reindex(cell).to_numpy(float) / size
    w[~d.phase.isin(phases).to_numpy()] = 0.
    return w


def _aggregate(d, w, values):
    """Weighted per-session means per window, then equal-session means."""
    rows = []
    for context, dirs in DIRECTIONS.items():
        for rare, kind in [(False, "common"), (True, "rare")]:
            sel = (d.true_block.isin(dirs) & d.is_rare.eq(rare)).to_numpy() & (w > 0)
            g = d.loc[sel, ["session_id", "phase"]].assign(w=w[sel])
            for name, v in values.items():
                g[name] = v[sel] * w[sel]
            yield context, kind, g


def standardize(design, fit):
    """Predictions for every balanced row under each window assignment, with
    that row's own stimulus and history: late - early is the window effect."""
    d = design.data
    phases = list(PHASES) if design.mode == "three_phase" else [PHASES[1], PHASES[2]]
    w = balance_weights(d, phases)
    base = design.X @ fit.beta - design.X[:, design.age_indices] @ fit.beta[design.age_indices]
    pred = {}
    for ph in PHASES:
        m, _ = age_columns(d, design.mode, ph)
        pred[ph] = expit(base + m @ fit.beta[design.age_indices])
    rows = []
    for context, kind, g in _aggregate(d, w, pred):
        s = g.drop(columns="phase").groupby("session_id").sum()
        for ph in PHASES:
            s[ph] = s[ph] / s.w
        rows.append(dict(context=context, condition=kind, n_sessions=len(s), contrast=(s[PHASES[2]] - s[PHASES[0]]).mean(), contrast_mid=(s[PHASES[2]] - s[PHASES[1]]).mean(),
                         **{ph: s[ph].mean() for ph in PHASES}))
    return pd.DataFrame(rows)


def robust_bootstrap(design, point, reps, seed):
    """C3 moving-block bootstrap (span 3). A draw that leaves a session's side
    offset unidentified is redrawn and counted."""
    rng = np.random.default_rng(seed); out = []; redraws = 0
    while len(out) < reps:
        w = c3.bootstrap_weights(design.data, rng, 3)
        try:
            fit = c3.fit_logistic(design, w, start=point.beta)
        except (ValueError, RuntimeError):
            redraws += 1
            if redraws > reps:
                raise
            continue
        out.append(standardize(design, fit).assign(replicate=len(out)))
    return pd.concat(out, ignore_index=True), redraws


def observed(d):
    """Stimulus-balanced observed P(opposite-block choice) per window:
    balanced weighted session means, then equal-session mean +/- SEM.
    Also returns the unbalanced trial counts per window."""
    w = balance_weights(d, list(PHASES))
    rows = []
    y = d.against_block.to_numpy(float)
    for context, kind, g in _aggregate(d, w, {"y": y}):
        s = g.groupby(["session_id", "phase"])[["w", "y"]].sum()
        s = (s.y / s.w).rename("mean").reset_index()
        raw = d[d.true_block.isin(DIRECTIONS[context]) & d.is_rare.eq(kind == "rare")]
        for ph in PHASES:
            h = s[s.phase.eq(ph)]
            rows.append(dict(context=context, condition=kind, phase=ph, mean=h["mean"].mean(), sem=h["mean"].sem(), n_sessions=len(h),
                             n_trials=int(raw.phase.eq(ph).sum()), n_balanced_trials=int((g.phase.eq(ph)).sum())))
    return pd.DataFrame(rows)


def window_scan(full, reps=2000, seed=SEED):
    """Late window = last W trials (W = 1..7) vs the fixed 9-15 reference.
    Stimulus-balanced per session (same cells as above); session bootstrap.
    index = mean of the common and rare changes in P(opposite): anticipation
    predicts both positive; a pure accuracy change gives opposite signs."""
    v = full[full.choice_eligible & full.correct.notna() & full.warm_up.eq(0) & full.true_block.isin(["S", "L"]) & full.complete_block]
    rng = np.random.default_rng(seed); rows = []
    for context, dirs in DIRECTIONS.items():
        for W in SCAN_W:
            d = v[v.true_block.isin(dirs)]
            d = d.assign(phase=np.where(d.block_age.between(*MID), "ref", np.where(d.from_end.le(W), "late", "x")))
            d = d[d.phase.ne("x")].reset_index(drop=True)
            w = balance_weights(d, ["ref", "late"])
            g = d.assign(w=w, wy=w * d.against_block)
            g = g[g.w > 0].groupby(["session_id", "is_rare", "phase"])[["w", "wy"]].sum()
            g = (g.wy / g.w).unstack("phase")
            g = (g.late - g.ref).unstack("is_rare").rename(columns={False: "common", True: "rare"})
            g = g.reindex(columns=["common", "rare"]).dropna()
            g["index"] = g[["common", "rare"]].mean(axis=1)
            x = g.to_numpy(); boot = np.array([x[rng.integers(0, len(x), len(x))].mean(0) for _ in range(reps)])
            lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
            for k, name in enumerate(["common", "rare", "index"]):
                rows.append(dict(context=context, W=W, measure=name, mean=x[:, k].mean(), lo=lo[k], hi=hi[k], n_sessions=len(x)))
    return pd.DataFrame(rows)


def performance(full):
    """Accuracy on neutral-block, common and rare trials, split by stimulus
    category (short vs long trials). Equal-session mean +/- between-session SEM."""
    v = full[full.choice_eligible & full.correct.notna() & full.warm_up.eq(0)].copy()
    v["condition"] = np.where(v.true_block.eq("N"), "Neutral", np.where(v.is_rare, "Rare", "Common"))
    v["trial_type"] = np.where(v.category_long.eq(1), "Long", "Short")
    s = v.groupby(["condition", "trial_type", "session_id"]).correct.agg(["mean", "size"]).reset_index()
    return s.groupby(["condition", "trial_type"]).agg(mean=("mean", "mean"), sem=("mean", "sem"), n_sessions=("mean", "size"), n_trials=("size", "sum")).reset_index()


def run_cluster(args):
    cluster, reps = args
    raw_cache = {}
    for mouse in ["MC06", "MC07", "MC08"]:
        cols = ["session_idx", "session_date", "trial_isi", "trial_type", "block_type", "warm_up", "outcome", "Contingency_idx", "lick_side", "opto_tag", "jitter_flag", "Anti_bias"]
        raw = pd.read_csv(RAW_ROOT / f"{mouse}_final_data.csv", usecols=cols)
        raw["source_trial_index"] = raw.groupby("session_idx", sort=False).cumcount()
        raw_cache[mouse] = raw
    with threadpool_limits(limits=1):
        raw, audit = load_cluster(cluster, raw_cache)
        full = add_windows(c3.prepare(raw))
        d = full[full.eligible].reset_index(drop=True)
        result = {"cluster": cluster, "audit": audit, "observed": observed(d).assign(cluster=cluster)}
        for mode, n in [("binary", reps), ("three_phase", reps)]:
            dm = d if mode == "three_phase" else d[d.phase.ne(PHASES[0])].reset_index(drop=True)
            design = build_design(dm, mode)
            fit = c3.fit_logistic(design)
            point = standardize(design, fit)
            draws, redraws = robust_bootstrap(design, fit, n, SEED + cluster)
            ci = draws.groupby(["context", "condition"])[["contrast", "contrast_mid", *PHASES]].quantile([.025, .975]).unstack()
            ci.columns = [f"{c}_{'lo' if q == .025 else 'hi'}" for c, q in ci.columns]
            point = point.merge(ci.reset_index(), on=["context", "condition"])
            result[mode] = point.assign(cluster=cluster, n_trials=len(dm), n_blocks=dm.block_uid.nunique(), n_sessions_total=d.session_id.nunique(), bootstrap_reps=n, redraws=redraws, fit_converged=fit.converged, fit_rank=fit.rank, fit_condition=fit.condition)
        result["scan"] = window_scan(full).assign(cluster=cluster)
        result["performance"] = performance(full).assign(cluster=cluster)
        late = d[d.phase.eq(PHASES[2])]
        result["support"] = d.groupby(["true_block", "is_rare", "phase"]).size().rename("n_trials").reset_index().assign(cluster=cluster)
        print(f"C{cluster}: {len(d)} trials, {d.session_id.nunique()} sessions, late={len(late)}", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=1000)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); tables = OUT / "tables"; tables.mkdir(exist_ok=True)
    with Pool(5) as pool:
        results = pool.map(run_cluster, [(c, a.bootstrap) for c in range(1, 6)])
    for key in ["audit", "observed", "binary", "three_phase", "support", "scan", "performance"]:
        pd.concat([r[key] for r in results], ignore_index=True).to_csv(tables / f"block_age_{key}.csv", index=False)
    from .report import make_report
    make_report(OUT)


if __name__ == "__main__":
    main()
