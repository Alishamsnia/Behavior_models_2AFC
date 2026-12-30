"""Audited conditional choice regression; run with ``python -m ...``.

This analysis uses no trial-pooled hypothesis tests and changes no existing
clustering/model results. All uncertainty is conditional on the selected cohort.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.special import expit
from threadpoolctl import threadpool_limits

REPO = Path(__file__).resolve().parents[2]
CLUSTER_ROOT = REPO / "results_post_analysis/expanded_model_comparison/pooled/clustering/sliding_window_pattern_exploration_zero_anchored_colstd_rowl2_ward_four_features_star"
RAW_ROOT = REPO.parents[1] / "Behavior/New_version"
DEFAULT_OUT = CLUSTER_ROOT / "09_cluster3_block_age_analysis"
SEED = 20261108
MICE = ("MC06", "MC07")
PHASES = ("8-14", "15-21", "22-28")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x), allow_nan=False) + "\n")


def bool_column(s):
    z = s.astype(str).str.lower()
    if not z.isin(["true", "false"]).all():
        raise ValueError(f"Invalid boolean field: {s.name}")
    return z.eq("true")


def load_inputs(root=CLUSTER_ROOT, raw_root=RAW_ROOT):
    """Revalidate original full timelines and choices, not a temporary cache."""
    label_path = root / "selected_session_clusters.csv"
    trial_path = root / "06_audit/reaction_time_trials.csv"
    all_labels = pd.read_csv(label_path)
    labels = all_labels.query("K == 5 and cluster_label == 3").copy()
    if len(labels) != 16 or labels.session_id.duplicated().any():
        raise ValueError("Expected 16 unique frozen K5-C3 sessions")
    if labels.groupby("subject").size().to_dict() != {"MC06": 5, "MC07": 11}:
        raise ValueError("Unexpected C3 mouse composition")
    if set(labels.session_id) != set(all_labels.query("K == 3 and cluster_label == 3").session_id):
        raise ValueError("Expected K3-C3 and K5-C3 to be identical")
    t = pd.read_csv(trial_path)
    t = t[t.session_id.isin(labels.session_id)].copy()
    for col in ["model_evaluated", "choice_eligible", "is_rare"]:
        t[col] = bool_column(t[col])
    if not t.split_role.eq("test").all():
        raise ValueError("Only original held-out sessions may be used")
    sources = {str(p): sha(p) for p in [label_path, trial_path]}
    audit, chunks = [], []
    raw_columns = ["session_idx", "session_date", "trial_isi", "trial_type", "block_type", "warm_up", "outcome", "Contingency_idx", "lick_side", "block_length", "opto_tag", "jitter_flag", "Anti_bias"]
    for mouse, frame in t.groupby("subject", sort=True):
        raw_path = raw_root / f"{mouse}_final_data.csv"
        raw = pd.read_csv(raw_path, usecols=raw_columns)
        sources[str(raw_path)] = sha(raw_path)
        raw["source_trial_index"] = raw.groupby("session_idx", sort=False).cumcount()
        if raw[["session_idx", "session_date"]].drop_duplicates().session_date.duplicated().any():
            raise ValueError("Session date does not uniquely identify a raw session")
        for sid, g in frame.groupby("session_id", sort=True):
            g = g.sort_values("source_trial_index").reset_index(drop=True)
            if not np.array_equal(g.source_trial_index, np.arange(len(g))):
                raise ValueError(f"Incomplete original timeline: {sid}")
            date = int(sid.rsplit("_", 2)[-2])
            r = raw[raw.session_date.eq(date)].sort_values("source_trial_index").reset_index(drop=True)
            if len(r) != len(g):
                raise ValueError(f"Raw trial population mismatch: {sid}")
            np.testing.assert_allclose(g.duration_s, r.trial_isi, atol=1e-10, rtol=0)
            for a, b in [(g.category_long, r.trial_type - 1), (g.true_block, r.block_type.map({0: "N", 1: "S", 2: "L"})), (g.warm_up, r.warm_up), (g.outcome, r.outcome)]:
                if not np.array_equal(a.to_numpy(), b.to_numpy()):
                    raise ValueError(f"Raw field mismatch: {sid}")
            if not r.Contingency_idx.eq(2).all():
                raise ValueError("Only the reverse Long/Left contingency is expected")
            raw_choice = r.lick_side.map({"Left": 1., "Right": 0.})
            valid = g.choice_eligible
            np.testing.assert_array_equal(g.loc[valid, "choice_long"], raw_choice.loc[valid])
            np.testing.assert_array_equal(g.loc[valid, "correct"], g.loc[valid, "choice_long"].eq(g.loc[valid, "category_long"]).astype(float))
            if r.opto_tag.ne(0).any() or r.jitter_flag.ne(0).any() or r.Anti_bias.ne(0).any():
                raise ValueError("Unexpected optogenetic/jitter/anti-bias trial in this cohort")
            g["session_date"] = date
            g["session_idx"] = r.session_idx.to_numpy()
            g["configured_block_length"] = r.block_length.to_numpy()
            chunks.append(g)
            audit.append(dict(subject=mouse, session_id=sid, session_date=date, n_raw=len(r), n_valid=int(valid.sum()), n_omissions=int((g.warm_up.eq(0) & ~valid).sum()), raw_verified=True))
    result = pd.concat(chunks, ignore_index=True).merge(labels[["subject", "session_id", "test_rank"]], on=["subject", "session_id"], validate="many_to_one")
    return labels, result, pd.DataFrame(audit), sources


def prepare(t):
    """Causal, session-continuous histories; invalid rows keep their positions."""
    chunks = []
    for sid, source in t.groupby("session_id", sort=False):
        g = source.sort_values("source_trial_index").reset_index(drop=True).copy()
        if not np.array_equal(g.source_trial_index, np.arange(len(g))):
            raise ValueError(f"Timeline gaps in {sid}")
        g["block_number"] = g.true_block.ne(g.true_block.shift()).cumsum()
        g["block_uid"] = sid + "|B" + g.block_number.astype(str)
        g["block_age"] = g.groupby("block_number").cumcount() + 1
        g["observed_block_length"] = g.groupby("block_number").block_number.transform("size")
        g["complete_block"] = g.block_number.ne(g.block_number.iloc[-1])
        biased = g.true_block.isin(["S", "L"])
        first_biased = g.loc[biased, "block_number"].min()
        g["first_biased_block"] = g.block_number.eq(first_biased)
        g["biased_block_order"] = (g.block_number - first_biased).clip(lower=0)
        # +1 denotes a long response in S blocks, a short response in L blocks.
        orientation = g.true_block.map({"S": 1., "L": -1., "N": 1.}).to_numpy()
        g["opposite_orientation"] = orientation
        g["against_block"] = np.where(g.true_block.eq("S"), g.choice_long, 1 - g.choice_long)
        g["duration_key"] = g.duration_s.round(3)
        g["is_rare"] = biased & g.category_long.ne(g.true_block.map({"S": 0, "L": 1}))
        g["phase"] = np.select([g.block_age.between(8, 14), g.block_age.between(15, 21), g.block_age.between(22, 28)], PHASES, default="outside")
        g["session_progress"] = g.source_trial_index / 300.
        g["session_progress_squared"] = g.session_progress ** 2
        # Outcome availability, including warm-up feedback, is reconstructed
        # independently of target choice eligibility (warm-up is not a target).
        feedback = g.outcome.replace({"RewardNaive": "Reward", "PunishNaive": "Punish"}).map({"Reward": 1., "Punish": 0.})
        valid = g.model_evaluated & g.choice_long.isin([0, 1]) & feedback.notna()
        action = pd.Series(np.where(valid, 2 * g.choice_long - 1, 0.))
        reward = pd.Series(np.where(valid, 2 * feedback - 1, 0.))
        wsls = action * reward
        # Feedback-category and WSLS signs coincide for valid two-choice trials;
        # never add both as duplicate regressors.
        np.testing.assert_array_equal(wsls[valid], 2 * g.loc[valid, "category_long"] - 1)
        missing = (~valid).astype(float)
        for lag in range(1, 11):
            for name, value in [("action", action), ("wsls", wsls), ("reward", reward), ("missing", missing)]:
                z = value.shift(lag, fill_value=0).to_numpy()
                g[f"{name}_lag{lag}"] = z * orientation if name in ["action", "wsls"] else z
        for alpha, tag in [(.05, "slow"), (.2, "fast")]:
            for name, values in [("action", action), ("wsls", wsls), ("missing", missing)]:
                # At t, the tail begins at t-6; t itself and lags1..5 do not
                # enter this trace. No normalization by future observations.
                state = 0.; updated = []
                for value in values:
                    state = (1 - alpha) * state + alpha * value
                    updated.append(state)
                tail = pd.Series(updated).shift(6, fill_value=0).to_numpy()
                g[f"{name}_tail_{tag}"] = tail * orientation if name != "missing" else tail
        g["primary_eligible"] = g.choice_eligible & g.correct.notna() & g.warm_up.eq(0) & biased & g.block_age.between(8, 28)
        chunks.append(g)
    return pd.concat(chunks, ignore_index=True)


def add_static_prior(t, labels):
    chunks, sources = [], {}
    for row in labels.itertuples():
        folder = REPO / "results_sliding_window/M2_hmm_static_v1" / row.subject / "full_session_matched_v1"
        paths = list(folder.glob(f"window_{row.window_id:03d}_*/trial_predictions.csv"))
        if len(paths) != 1:
            raise ValueError(f"No unique static-context prediction: {row.session_id}")
        p = paths[0]
        z = pd.read_csv(p, usecols=["session_id", "source_trial_index", "split_role", "duration_s", "choice_long", "model_prior_long"])
        z = z[z.split_role.eq("test") & z.session_id.eq(row.session_id)].sort_values("source_trial_index")
        g = t[t.session_id.eq(row.session_id)].sort_values("source_trial_index").copy()
        np.testing.assert_array_equal(g.source_trial_index, z.source_trial_index)
        np.testing.assert_allclose(g.duration_s, z.duration_s, atol=1e-10, rtol=0)
        np.testing.assert_allclose(g.choice_long, z.choice_long, equal_nan=True)
        prior = np.clip(z.model_prior_long.to_numpy(), 1e-6, 1 - 1e-6)
        g["static_prior_logit"] = np.log(prior / (1 - prior)) * g.opposite_orientation
        chunks.append(g); sources[str(p)] = sha(p)
    return pd.concat(chunks, ignore_index=True), sources


@dataclass(frozen=True)
class Spec:
    name: str = "primary"
    age_mode: str = "binary"
    lags: int = 5
    fast: bool = False
    static: bool = False
    mouse_history: bool = False
    nonlinear_history: bool = False
    ridge: float = .5
    late_start: int = 22
    subset: str = "all"


def select(t, spec):
    mask = t.primary_eligible.copy()
    if spec.subset == "complete":
        mask &= t.complete_block
    elif spec.subset == "exclude_first":
        mask &= ~t.first_biased_block
    elif spec.subset == "hardest":
        mask &= t.duration_key.isin([.8, 1.7])
    elif spec.subset != "all":
        raise ValueError(spec.subset)
    # Threshold sensitivity omits trial22; baseline remains exactly ages8..21.
    if spec.late_start == 23:
        mask &= t.block_age.ne(22)
    return t[mask].reset_index(drop=True)


@dataclass
class Design:
    X: np.ndarray
    names: list[str]
    penalty: np.ndarray
    scale: np.ndarray
    age_indices: list[int]
    data: pd.DataFrame
    spec: Spec

    def at_age(self, age):
        result = self.X.copy()
        result[:, self.age_indices] = age_columns(self.data, self.spec, age)[0]
        return result


def age_columns(d, spec, override=None):
    age = d.block_age.to_numpy() if override is None else np.full(len(d), override)
    if spec.age_mode == "binary":
        terms = [("late", (age >= spec.late_start).astype(float))]
    elif spec.age_mode == "three_phase":
        terms = [("middle", ((age >= 15) & (age <= 21)).astype(float)), ("late", (age >= spec.late_start).astype(float))]
    elif spec.age_mode == "hinge":
        terms = [("linear_age", (age - 14) / 7), ("late_hinge", np.maximum(age - 21, 0) / 7)]
    else:
        raise ValueError(spec.age_mode)
    cols, names = [], []
    for mouse in MICE:
        for rare in [False, True]:
            mask = (d.subject.eq(mouse) & d.is_rare.eq(rare)).to_numpy(float)
            for term, value in terms:
                cols.append(value * mask)
                names.append(f"age:{mouse}:{'rare' if rare else 'common'}:{term}")
    return np.column_stack(cols), names


def build_design(d, spec=Spec()):
    cols = [np.ones(len(d))]; names = ["intercept"]; penalties = [0.]; scales = [False]

    def add(name, v, penalty=spec.ridge, scale=False):
        names.append(name); cols.append(np.asarray(v, float)); penalties.append(penalty); scales.append(scale)

    # Fixed treatment coding. All intercept/side session offsets are unpenalized.
    cells = d.true_block + ":" + d.duration_key.map(lambda v: f"{v:.3f}")
    for cell in sorted(cells.unique())[1:]:
        add("stimulus:" + cell, cells.eq(cell))
    sessions = sorted(d.session_id.unique())
    side = np.where(d.true_block.eq("S"), 1., -1.)
    for session in sessions[1:]:
        add("session:" + session, d.session_id.eq(session), 0.)
        add("session_side:" + session, d.session_id.eq(session) * side, 0.)
    history = []
    for lag in range(1, spec.lags + 1):
        for kind in ["action", "wsls", "reward", "missing"]:
            name = f"{kind}_lag{lag}"; add(name, d[name], scale=True); history.append(name)
    for tag in (["slow", "fast"] if spec.fast else ["slow"]):
        for kind in ["action", "wsls", "missing"]:
            name = f"{kind}_tail_{tag}"; add(name, d[name], scale=True); history.append(name)
    if spec.nonlinear_history:
        for kind in ["action", "wsls"]:
            v = d[f"{kind}_tail_slow"]
            add(f"{kind}_tail_squared", v ** 2, scale=True)
            add(f"{kind}_lag1_by_tail", d[f"{kind}_lag1"] * v, scale=True)
    if spec.mouse_history:
        for name in history:
            add("MC07_by:" + name, d[name] * d.subject.eq("MC07"), scale=True)
    for name in ["session_progress", "session_progress_squared", "biased_block_order"]:
        add(name, d[name], scale=True)
    if spec.static:
        add("static_prior_logit", d.static_prior_logit, scale=True)
    age, age_names = age_columns(d, spec)
    age_indices = list(range(len(names), len(names) + len(age_names)))
    for i, name in enumerate(age_names):
        add(name, age[:, i])
    X = np.column_stack(cols)
    if not np.isfinite(X).all():
        raise ValueError("Nonfinite design")
    return Design(X, names, np.asarray(penalties), np.asarray(scales), age_indices, d, spec)


@dataclass
class Fit:
    beta: np.ndarray
    converged: bool
    iterations: int
    gradient_max: float
    n_active: int
    condition: float
    rank: int


def fit_logistic(design, weights=None, include_age=True, start=None):
    """Newton logistic fit: sum(w*NLL) + 0.5*sum(lambda*beta_scaled**2).

    Continuous history/progress features use training-only weighted centering
    and scaling. Binary treatment columns keep their fixed 0/1 coding.
    """
    X = design.X; y = design.data.against_block.to_numpy(float)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError("Empty/negative fit weights")
    mu = np.average(X, axis=0, weights=w)
    sd = np.sqrt(np.average((X - mu) ** 2, axis=0, weights=w))
    active = sd > 1e-10; active[0] = True
    if not include_age:
        active[design.age_indices] = False
    center = np.where(design.scale, mu, 0.)
    scale = np.where(design.scale & (sd > 1e-10), sd, 1.)
    Z = ((X - center) / scale)[:, active]
    penalty = design.penalty[active]
    unpenalized = Z[:, penalty == 0]
    gram = unpenalized.T @ (w[:, None] * unpenalized)
    if np.linalg.matrix_rank(gram) < len(gram):
        raise ValueError("Unidentified unpenalized intercept/side offsets in training sample")
    beta = np.zeros(Z.shape[1])
    if start is not None:
        beta = (start * scale)[active]
        beta[0] = start[0] + np.dot(center[1:], start[1:])
    def objective(b):
        eta = Z @ b
        return float(np.dot(w, np.logaddexp(0, eta) - y * eta) + .5 * np.dot(penalty, b * b))
    converged = False
    for iteration in range(1, 101):
        p = expit(Z @ beta)
        gradient = Z.T @ (w * (p - y)) + penalty * beta
        if np.max(np.abs(gradient)) / w.sum() < 1e-8:
            converged = True; break
        hessian = Z.T @ ((w * p * (1 - p))[:, None] * Z) + np.diag(penalty)
        # A numerical stabilizer is not a substantive ridge on intercepts.
        step = solve(hessian + np.eye(len(beta)) * 1e-10, gradient, assume_a="pos")
        old = objective(beta); fraction = 1.
        while fraction > 2 ** -20:
            candidate = beta - fraction * step
            if objective(candidate) <= old - 1e-4 * fraction * np.dot(gradient, step):
                break
            fraction *= .5
        beta = candidate
    p = expit(Z @ beta)
    gradient = Z.T @ (w * (p - y)) + penalty * beta
    gmax = float(np.max(np.abs(gradient)) / w.sum())
    if not converged and gmax < 1e-7:
        converged = True
    if not converged or not np.isfinite(beta).all():
        raise RuntimeError(f"Logistic fit failed: gradient={gmax}, iterations={iteration}")
    full = np.zeros(X.shape[1]); full[active] = beta / scale[active]
    full[0] -= np.dot(center[1:], full[1:])
    # Conditioning is audited for original fits, not repeated resamples.
    sv = np.linalg.svd(Z[w > 0], compute_uv=False) if start is None else np.array([])
    condition = float(sv[0] / sv[-1]) if len(sv) and sv[-1] > 0 else 0.
    rank = int(np.sum(sv > sv[0] * 1e-10)) if len(sv) else -1
    return Fit(full, converged, iteration, gmax, int(active.sum()), condition, rank)


def reference_weights(d, three_phase=False, late_start=22):
    """Fixed original overlap population: sensory cells shared across phases.

    Every session/category is normalized separately later. Cells get minimum
    phase-count weights; within a cell, phases get equal reference mass.
    This balances current stimulus and direction, not all history variables.
    """
    phase = np.where(d.block_age >= late_start, "late", "earlier")
    if three_phase:
        phase = d.phase.to_numpy()
    phases = list(PHASES) if three_phase else ["earlier", "late"]
    table = d[["session_id", "duration_key", "true_block"]].copy()
    table["phase_ref"] = phase
    keys = ["session_id", "duration_key", "true_block"]
    counts = table.groupby(keys + ["phase_ref"]).size().unstack("phase_ref", fill_value=0).reindex(columns=phases, fill_value=0)
    supported = counts.gt(0).all(axis=1)
    minima = counts.min(axis=1).where(supported, 0.)
    cell_index = pd.MultiIndex.from_frame(table[keys])
    sizes = table.groupby(keys + ["phase_ref"])["phase_ref"].transform("size").to_numpy(float)
    weights = minima.reindex(cell_index).to_numpy() / (len(phases) * sizes)
    if not np.isfinite(weights).all():
        raise ValueError("Invalid overlap weights")
    return weights, counts.reset_index().assign(supported=supported.to_numpy(), minimum_count=minima.to_numpy())


def standardize(design, fit, weights=None):
    """Identical nuisance rows under early/late age interventions; fixed support."""
    d, spec = design.data, design.spec
    ref, _ = reference_weights(d, spec.age_mode == "three_phase", spec.late_start)
    if weights is not None:
        ref = ref * weights
    early_ages = list(range(8, 22))
    late_ages = list(range(spec.late_start, 29))
    # Averaging ages exactly implements the declared equal-trial-age target.
    age_grid = sorted(set(early_ages + late_ages))
    base_eta = design.X @ fit.beta - design.X[:, design.age_indices] @ fit.beta[design.age_indices]
    unique_predictions = {}
    pred = {}
    for age in age_grid:
        key = (int(age >= spec.late_start),) if spec.age_mode == "binary" else ((int(15 <= age <= 21), int(age >= spec.late_start)) if spec.age_mode == "three_phase" else (age,))
        if key not in unique_predictions:
            age_matrix, _ = age_columns(d, spec, age)
            unique_predictions[key] = expit(base_eta + age_matrix @ fit.beta[design.age_indices])
        pred[age] = unique_predictions[key]
    early = np.mean([pred[age] for age in early_ages], axis=0)
    late = np.mean([pred[age] for age in late_ages], axis=0)
    frame = d[["subject", "session_id", "is_rare"]].copy()
    frame["reference_weight"] = ref
    frame["early_sum"] = ref * early; frame["late_sum"] = ref * late
    for phase, ages in zip(PHASES, [range(8, 15), range(15, 22), late_ages]):
        frame[phase] = ref * np.mean([pred[age] for age in ages], axis=0)
    frame = frame.groupby(["subject", "session_id", "is_rare"], observed=True).sum().reset_index()
    frame = frame[frame.reference_weight > 0].copy()
    for col in ["early_sum", "late_sum", *PHASES]:
        frame[col] /= frame.reference_weight
    frame = frame.rename(columns={"early_sum": "early_probability", "late_sum": "late_probability"})
    frame["contrast"] = frame.late_probability - frame.early_probability
    rows = []
    for mouse in MICE:
        for rare, kind in [(False, "common"), (True, "rare")]:
            g = frame[frame.subject.eq(mouse) & frame.is_rare.eq(rare)]
            if g.empty:
                raise ValueError(f"No overlap support: {mouse}/{kind}")
            rows.append(dict(subject=mouse, condition=kind, n_sessions=g.session_id.nunique(), early_probability=g.early_probability.mean(), late_probability=g.late_probability.mean(), contrast=g.contrast.mean(), **{phase: g[phase].mean() for phase in PHASES}))
        a = [r for r in rows if r["subject"] == mouse]
        rows.append(dict(subject=mouse, condition="balanced", n_sessions=frame[frame.subject.eq(mouse)].session_id.nunique(), **{col: float(np.mean([r[col] for r in a])) for col in ["early_probability", "late_probability", "contrast", *PHASES]}))
    for kind in ["common", "rare", "balanced"]:
        a = [r for r in rows if r["condition"] == kind]
        rows.append(dict(subject="Equal mouse", condition=kind, n_sessions=frame.session_id.nunique(), **{col: float(np.mean([r[col] for r in a])) for col in ["early_probability", "late_probability", "contrast", *PHASES]}))
    return pd.DataFrame(rows), frame


def bootstrap_weights(d, rng, span=3):
    """Circular moving groups of observed blocks, independently per session.

    Histories remain attached to original rows; sampled blocks are not stitched.
    Partial final blocks remain right-censored. Span1 independently samples
    blocks within session AND direction, preserving identified side offsets.
    """
    weights = np.zeros(len(d))
    for _, idx in d.groupby("session_id", sort=False).groups.items():
        idx = np.asarray(idx)
        blocks = d.loc[idx, "block_number"].unique()
        n = len(blocks)
        if span == 1:
            directions = d.loc[idx].groupby("block_number", sort=False).true_block.first().reindex(blocks).to_numpy()
            pieces = []
            for direction in np.unique(directions):
                positions = np.flatnonzero(directions == direction)
                pieces.append(rng.choice(positions, size=len(positions), replace=True))
            sampled = np.concatenate(pieces)
        else:
            starts = rng.integers(0, n, size=int(np.ceil(n / span)))
            sampled = np.concatenate([(s + np.arange(span)) % n for s in starts])[:n]
        counts = np.bincount(sampled, minlength=n)
        mapping = dict(zip(blocks, counts))
        weights[idx] = d.loc[idx, "block_number"].map(mapping)
    return weights


def bootstrap(design, point, repetitions=1000, span=3, seed=SEED):
    rng = np.random.default_rng(seed); rows = []; fits = []
    for b in range(repetitions):
        w = bootstrap_weights(design.data, rng, span)
        fit = fit_logistic(design, w, start=point.beta)
        # Hold original covariate/support reference fixed: conditional inference.
        est, _ = standardize(design, fit)
        rows.append(est.assign(replicate=b, block_span=span))
        fits.append(dict(replicate=b, block_span=span, converged=fit.converged, gradient_max=fit.gradient_max, iterations=fit.iterations, n_active=fit.n_active))
        if (b + 1) % 100 == 0:
            print(f"Bootstrap span={span}: {b + 1}/{repetitions}", flush=True)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(fits)


def attach_intervals(point, draws):
    keys = ["subject", "condition"]
    intervals = draws.groupby(keys).contrast.quantile([.025, .975]).unstack().rename(columns={.025: "ci_low", .975: "ci_high"}).reset_index()
    return point.merge(intervals, on=keys, validate="one_to_one")


def cv_splits(d, scheme="forward", folds=3):
    """Forward primary CV never trains on later blocks of the same session."""
    for fold in range(folds):
        train = np.zeros(len(d), bool); test = np.zeros(len(d), bool)
        for _, idx in d.groupby("session_id", sort=False).groups.items():
            idx = np.asarray(idx); blocks = d.loc[idx, "block_number"].unique()
            n = len(blocks)
            if scheme == "forward":
                cut = max(2, n // 2)
                chunks = np.array_split(blocks[cut:], folds)
                target = chunks[fold]
                if len(target) == 0:
                    continue
                train_blocks = blocks[blocks < target.min()]
            elif scheme == "interleaved":
                target = blocks[np.arange(n) % folds == fold]
                train_blocks = blocks[np.arange(n) % folds != fold]
            else:
                raise ValueError(scheme)
            train[idx] = d.loc[idx, "block_number"].isin(train_blocks)
            test[idx] = d.loc[idx, "block_number"].isin(target)
        if np.any(train & test) or not train.any() or not test.any():
            raise ValueError("Invalid whole-block fold")
        if set(d.loc[train, "block_uid"]) & set(d.loc[test, "block_uid"]):
            raise ValueError("Block leakage")
        yield fold, train, test


def cross_validate(design, scheme="forward", folds=3):
    records, audit = [], []
    for fold, train, test in cv_splits(design.data, scheme, folds):
        # Full column vocabulary is fixed by the task/cohort; scaling and active
        # columns are learned using training rows only by fit_logistic.
        baseline = fit_logistic(design, train.astype(float), include_age=False)
        age = fit_logistic(design, train.astype(float), include_age=True)
        X = design.X[test]; y = design.data.loc[test, "against_block"].to_numpy()
        p0 = expit(X @ baseline.beta); p1 = expit(X @ age.beta)
        z = design.data.loc[test, ["subject", "session_id", "block_uid", "block_number", "block_age", "is_rare", "source_trial_index"]].copy()
        z["choice_against_block"] = y; z["baseline_probability"] = p0; z["age_probability"] = p1
        z["baseline_nll"] = np.logaddexp(0, X @ baseline.beta) - y * (X @ baseline.beta)
        z["age_nll"] = np.logaddexp(0, X @ age.beta) - y * (X @ age.beta)
        z["gain_nats_per_trial"] = z.baseline_nll - z.age_nll
        z["fold"] = fold; z["scheme"] = scheme; records.append(z)
        audit.append(dict(scheme=scheme, fold=fold, train_n=int(train.sum()), test_n=int(test.sum()), train_blocks=design.data.loc[train, "block_uid"].nunique(), test_blocks=design.data.loc[test, "block_uid"].nunique(), block_overlap=0, baseline_converged=baseline.converged, age_converged=age.converged, baseline_gradient=baseline.gradient_max, age_gradient=age.gradient_max))
    result = pd.concat(records, ignore_index=True)
    if result.duplicated(["session_id", "source_trial_index"]).any():
        raise ValueError("A validation target was predicted more than once")
    return result, pd.DataFrame(audit)


def cv_summary(predictions):
    per_session = predictions.groupby(["scheme", "subject", "session_id"]).agg(n_trials=("gain_nats_per_trial", "size"), n_blocks=("block_uid", "nunique"), baseline_nll=("baseline_nll", "mean"), age_nll=("age_nll", "mean"), gain_nats_per_trial=("gain_nats_per_trial", "mean")).reset_index()
    mice = per_session.groupby(["scheme", "subject"]).agg(n_sessions=("session_id", "nunique"), baseline_nll=("baseline_nll", "mean"), age_nll=("age_nll", "mean"), gain_nats_per_trial=("gain_nats_per_trial", "mean")).reset_index()
    equal = mice.groupby("scheme")[["baseline_nll", "age_nll", "gain_nats_per_trial"]].mean().reset_index().assign(subject="Equal mouse", n_sessions=16)
    return per_session, pd.concat([mice, equal], ignore_index=True)


def cv_gain_intervals(predictions, repetitions=1000):
    """Uncertainty of fixed out-of-fold paired losses; no model refitting.

    This is separate from regression-effect uncertainty and does not estimate
    variability of the entire model-fitting/CV procedure.
    """
    rng = np.random.default_rng(SEED + 2); records = []
    for scheme, data in predictions.groupby("scheme", sort=True):
        groups = []
        for (mouse, sid), g in data.groupby(["subject", "session_id"], sort=True):
            b = g.groupby("block_number", sort=True).gain_nats_per_trial.agg(["sum", "size"])
            groups.append((mouse, sid, b["sum"].to_numpy(), b["size"].to_numpy()))
        for rep in range(repetitions):
            mice = {m: [] for m in MICE}
            for mouse, sid, sums, sizes in groups:
                n = len(sums)
                # A circular draw whose span equals n always includes every
                # block once. Shorten the span to retain resampling variability.
                span = min(3, max(1, n - 1))
                starts = rng.integers(0, n, size=int(np.ceil(n / span)))
                sample = np.concatenate([(s + np.arange(span)) % n for s in starts])[:n]
                mice[mouse].append(sums[sample].sum() / sizes[sample].sum())
            means = {mouse: float(np.mean(vals)) for mouse, vals in mice.items()}
            means["Equal mouse"] = float(np.mean(list(means.values())))
            records.extend(dict(scheme=scheme, subject=mouse, replicate=rep, gain_nats_per_trial=value) for mouse, value in means.items())
    draws = pd.DataFrame(records)
    intervals = draws.groupby(["scheme", "subject"]).gain_nats_per_trial.quantile([.025, .975]).unstack().rename(columns={.025: "gain_ci_low", .975: "gain_ci_high"}).reset_index()
    return draws, intervals


def run(output=DEFAULT_OUT, repetitions=1000, sensitivity_repetitions=500):
    started = time.time(); output = Path(output); tables = output / "tables"
    output.mkdir(parents=True, exist_ok=True); tables.mkdir(exist_ok=True)
    # A failed rerun must never leave a previous complete:true claim in place.
    (output / "completion.json").unlink(missing_ok=True)
    json_write(output / "run_status.json", dict(complete=False, status="running"))
    labels, raw, audit, sources = load_inputs()
    full = prepare(raw)
    full, static_sources = add_static_prior(full, labels); sources.update(static_sources)
    full = full.sort_values(["subject", "test_rank", "source_trial_index"]).reset_index(drop=True)
    if int((full.choice_eligible & full.true_block.isin(["S", "L"])).sum()) != 3854:
        raise ValueError("Unexpected biased-block trial count")
    if len(full[full.true_block.isin(["S", "L"]) & full.block_age.le(4) & full.is_rare]):
        raise ValueError("Unexpected rare stimulus in forced common prefix")
    labels.to_csv(tables / "session_clusters_used.csv", index=False)
    audit.to_csv(tables / "raw_input_audit.csv", index=False)
    full.to_csv(tables / "annotated_full_timeline.csv", index=False)
    blocks = full[full.true_block.isin(["S", "L"])].groupby(["subject", "session_id", "block_uid"], sort=False).agg(block_number=("block_number", "first"), block_direction=("true_block", "first"), observed_length=("observed_block_length", "first"), complete=("complete_block", "first"), block_order=("biased_block_order", "first"), n_valid=("choice_eligible", "sum"), accuracy=("correct", "mean"), rare_fraction=("is_rare", "mean")) .reset_index()
    blocks.to_csv(tables / "formal_block_audit.csv", index=False)
    spec = Spec(); d = select(full, spec); design = build_design(d, spec)
    d.to_csv(tables / "primary_eligible_trials.csv", index=False)
    _, overlap = reference_weights(d); overlap.to_csv(tables / "primary_overlap_cells.csv", index=False)
    support = d.groupby(["subject", "session_id", "phase", "is_rare"], observed=True).agg(n_trials=("against_block", "size"), n_blocks=("block_uid", "nunique"), opposite_choice=("against_block", "mean"), accuracy=("correct", "mean")).reset_index()
    support.to_csv(tables / "phase_support_and_raw_behavior.csv", index=False)
    point_fit = fit_logistic(design); point, session = standardize(design, point_fit)
    pd.DataFrame(dict(feature=design.names, coefficient=point_fit.beta, penalty=design.penalty, continuous_scaled=design.scale)).to_csv(tables / "primary_coefficients.csv", index=False)
    session.to_csv(tables / "primary_standardized_session_contrasts.csv", index=False)
    print(f"Primary: {len(d)} trials, {d.session_id.nunique()} sessions; {point_fit.n_active} active coefficients", flush=True)
    draws, bootstrap_audit = bootstrap(design, point_fit, repetitions, span=3)
    draws.to_csv(tables / "moving_block_bootstrap_draws.csv", index=False)
    bootstrap_audit.to_csv(tables / "bootstrap_fit_audit.csv", index=False)
    result = attach_intervals(point, draws); result.to_csv(tables / "primary_results.csv", index=False)
    iid, iid_audit = bootstrap(design, point_fit, sensitivity_repetitions, span=1, seed=SEED + 1)
    iid.to_csv(tables / "iid_block_bootstrap_draws.csv", index=False)
    iid_audit.to_csv(tables / "iid_bootstrap_fit_audit.csv", index=False)
    attach_intervals(point, iid).to_csv(tables / "iid_block_results.csv", index=False)
    predictions, fold_audits = [], []
    for scheme, folds in [("forward", 3), ("interleaved", 5)]:
        p, a = cross_validate(design, scheme, folds); predictions.append(p); fold_audits.append(a)
    predictions = pd.concat(predictions, ignore_index=True)
    predictions.to_csv(tables / "held_out_predictions.csv", index=False)
    pd.concat(fold_audits).to_csv(tables / "cross_validation_fold_audit.csv", index=False)
    cv_sessions, cv = cv_summary(predictions)
    cv_draws, cv_intervals = cv_gain_intervals(predictions, repetitions)
    cv = cv.merge(cv_intervals, on=["scheme", "subject"], validate="one_to_one")
    cv_draws.to_csv(tables / "fixed_prediction_gain_bootstrap_draws.csv", index=False)
    cv_sessions.to_csv(tables / "cross_validation_by_session.csv", index=False)
    cv.to_csv(tables / "cross_validation_summary.csv", index=False)
    variants = [replace(spec, name="three_phase", age_mode="three_phase"), replace(spec, name="linear_plus_late_hinge", age_mode="hinge"), replace(spec, name="ten_lags", lags=10), replace(spec, name="two_memory_scales", fast=True), replace(spec, name="nonlinear_history", nonlinear_history=True), replace(spec, name="mouse_specific_history", mouse_history=True), replace(spec, name="static_context_prior", static=True), replace(spec, name="completed_blocks", subset="complete"), replace(spec, name="exclude_first_biased", subset="exclude_first"), replace(spec, name="hardest_stimuli", subset="hardest"), replace(spec, name="late_from_trial23", late_start=23), replace(spec, name="weaker_penalty", ridge=.05), replace(spec, name="stronger_penalty", ridge=2.)]
    sensitivities = [result.assign(specification="primary", n_trials=len(d))]; fit_rows = []
    phase_plot = None
    for variant in variants:
        vd = select(full, variant); vdesign = build_design(vd, variant); vf = fit_logistic(vdesign)
        ve, _ = standardize(vdesign, vf)
        sensitivities.append(ve.assign(specification=variant.name, n_trials=len(vd)))
        fit_rows.append(dict(specification=variant.name, n_trials=len(vd), active=vf.n_active, rank=vf.rank, condition=vf.condition, gradient=vf.gradient_max, iterations=vf.iterations))
        if variant.name == "three_phase":
            phase_plot = ve
        print("Sensitivity", variant.name, flush=True)
    sensitivity_table = pd.concat(sensitivities, ignore_index=True)
    sensitivity_table.to_csv(tables / "sensitivity_results.csv", index=False)
    pd.DataFrame(fit_rows).to_csv(tables / "sensitivity_fit_audit.csv", index=False)
    phase_plot.to_csv(tables / "three_phase_standardized_probabilities.csv", index=False)
    loso = []
    for sid in d.session_id.unique():
        ld = d[d.session_id.ne(sid)].reset_index(drop=True); ldesign = build_design(ld, spec)
        lf = fit_logistic(ldesign); le, _ = standardize(ldesign, lf)
        loso.append(le.assign(omitted_session=sid))
    pd.concat(loso).to_csv(tables / "leave_one_session_out.csv", index=False)
    primary_ref, _ = reference_weights(d)
    overlap_support = d.assign(reference_weight=primary_ref).groupby(["subject", "is_rare"]).agg(n_eligible=("source_trial_index", "size"), n_reference_rows=("reference_weight", lambda x: int((x > 0).sum())), n_sessions=("session_id", "nunique")).reset_index()
    overlap_support.to_csv(tables / "overlap_support_summary.csv", index=False)
    from .report import make_report
    metadata = dict(seed=SEED, cohort="frozen Ward K5 C3", cluster_k=5, cluster_label=3, mouse_sessions=labels.groupby("subject").size().to_dict(), primary_trials=len(d), primary_biased_blocks=d.block_uid.nunique(), completed_biased_blocks=int(blocks.complete.sum()), all_biased_blocks=len(blocks), primary_fit=point_fit.__dict__ | {"beta": point_fit.beta.tolist()}, bootstrap_repetitions=repetitions, sensitivity_bootstrap_repetitions=sensitivity_repetitions, primary_spec=spec.__dict__, elapsed_seconds=time.time() - started, versions={name: __import__(name).__version__ for name in ["numpy", "pandas", "scipy", "matplotlib", "sklearn"]})
    json_write(output / "analysis_manifest.json", metadata)
    json_write(output / "input_source_manifest.json", sources)
    make_report(output, full, d, blocks, result, draws, cv_sessions, cv, sensitivity_table, metadata)
    if any(sha(p) != value for p, value in sources.items()):
        raise RuntimeError("An input changed during analysis")
    json_write(output / "run_status.json", dict(complete=True, status="complete"))
    json_write(output / "completion.json", dict(complete=True, all_inputs_unchanged=True, n_primary=len(d), output_sha256={str(p.relative_to(output)): sha(p) for p in sorted(output.rglob("*")) if p.is_file() and p.name != "completion.json"}))
    print("COMPLETE", output, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--sensitivity-bootstrap", type=int, default=500)
    args = parser.parse_args()
    if args.bootstrap < 1 or args.sensitivity_bootstrap < 1:
        parser.error("Bootstrap counts must be positive")
    with threadpool_limits(limits=1):
        run(args.output, args.bootstrap, args.sensitivity_bootstrap)


if __name__ == "__main__":
    main()
