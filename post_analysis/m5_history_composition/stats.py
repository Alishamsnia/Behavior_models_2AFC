"""Session-local inference and fixed history-composition labels.

Scores (per trial, signed, nats/trial; frozen fitted joint M5, neutral-prior baseline):
  total history      H_t       = NLL_none - NLL_full
  last-in of k       L_{k,t}   = NLL_{N without k} - NLL_full
  Shapley of k       phi_{k,t} = sum_{S subset N\\{k}} |S|!(2-|S|)!/3! (NLL_S - NLL_{S+k})
Shapley values add up exactly to H. Each session is tested from its own trials only:
labels never depend on other sessions (seeds derive from the session id).
"""
from dataclasses import dataclass, asdict
from hashlib import sha256
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd

from .core import COMPONENTS
from .coalitions import name

GROUPS = {1: 'Action-history', 2: 'Dynamic-context', 3: 'WSLS-feedback', 4: 'Mixed-history', 5: 'No-history', 0: 'Uncertain'}
DOMINANT = {'action': 1, 'dynamic': 2, 'wsls': 3}
EPSILON = 1e-12


@dataclass(frozen=True)
class Rule:
    alpha: float = .05          # one-sided; Holm across the three Shapley tests within a session
    floor: float = .005         # minimum Shapley contribution (nats/trial) for a supported component
    dominance: float = .60      # share of positive Shapley history contribution
    block_length: int = 10
    replicates: int = 10000


def score_columns():
    return ['history_total', *[f'last_in_{k}' for k in COMPONENTS], *[f'shapley_{k}' for k in COMPONENTS]]


def trial_scores(losses):
    """Signed per-trial scores from the eight coalition NLL columns (NaN on unscored rows)."""
    full = frozenset(COMPONENTS)
    nll = lambda s: losses[f'nll__{name(frozenset(s))}'].to_numpy(float)
    out = {'history_total': nll(()) - nll(full)}
    for k in COMPONENTS:
        out[f'last_in_{k}'] = nll(full - {k}) - nll(full)
        others = [c for c in COMPONENTS if c != k]
        phi = 0.
        for r in range(3):
            for s in combinations(others, r):
                weight = factorial(r) * factorial(2 - r) / factorial(3)
                phi = phi + weight * (nll(s) - nll((*s, k)))
        out[f'shapley_{k}'] = phi
    frame = pd.DataFrame(out)[score_columns()]
    shap = frame[[f'shapley_{k}' for k in COMPONENTS]].sum(axis=1)
    ok = losses.evaluated.to_numpy()
    np.testing.assert_allclose(shap[ok], frame.history_total[ok], atol=1e-10, rtol=0)
    return frame


def session_seed(session_id, salt=0):
    return int.from_bytes(sha256(f'{session_id}|{salt}'.encode()).digest()[:8], 'little')


def block_bootstrap(d, mask, length, replicates, rng):
    """Moving-block bootstrap of masked means, all score columns jointly, exactly n timeline positions.

    Blocks are drawn on the original timeline (masked trials keep their spacing); the
    final block is truncated so every replicate spans the same n positions.
    """
    n, m = d.shape
    length = min(length, n)
    full_blocks, rest = divmod(n, length)
    cs = np.vstack([np.zeros((1, m)), np.cumsum(d, axis=0)])
    cm = np.concatenate([[0], np.cumsum(mask)])

    def sums(width):
        starts = n - width + 1
        return cs[width:width+starts] - cs[:starts], cm[width:width+starts] - cm[:starts], starts
    s_full, m_full, n_full = sums(length)
    if rest:
        s_rest, m_rest, n_rest = sums(rest)
    out = np.empty((replicates, m))
    for lo in range(0, replicates, 2000):
        hi = min(replicates, lo+2000)
        pick = rng.integers(0, n_full, size=(hi-lo, full_blocks))
        total_s, total_m = s_full[pick].sum(axis=1), m_full[pick].sum(axis=1)
        if rest:
            tail = rng.integers(0, n_rest, size=hi-lo)
            total_s, total_m = total_s + s_rest[tail], total_m + m_rest[tail]
        if (total_m == 0).any():
            raise ValueError('Bootstrap replicate without evaluated trials')
        out[lo:hi] = total_s / total_m[:, None]
    return out


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p, kind='stable')
    adjusted = np.minimum(1, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    result = np.empty_like(p)
    result[order] = adjusted
    return result


def bh(p):
    """Benjamini-Hochberg adjusted p values (cohort annotation only)."""
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p, kind='stable')
    ranked = p[order] * n / np.arange(1, n+1)
    adjusted = np.minimum(1, np.minimum.accumulate(ranked[::-1])[::-1])
    result = np.empty_like(p)
    result[order] = adjusted
    return result


def label(shapley, supported, history_supported, rule):
    """Fixed rule. shapley: (..., 3) signed; supported: (..., 3) bool; history_supported: (...) bool."""
    shapley, supported = np.asarray(shapley, float), np.asarray(supported, bool)
    positive = np.maximum(shapley, 0)
    share = positive / (positive.sum(axis=-1, keepdims=True) + EPSILON)
    dominant = supported & (share >= rule.dominance)
    out = np.zeros(shapley.shape[:-1], int)
    n_supported = supported.sum(axis=-1)
    out = np.where(n_supported >= 2, 4, out)
    for k, code in DOMINANT.items():
        out = np.where(dominant[..., COMPONENTS.index(k)], code, out)
    return np.where(~np.asarray(history_supported, bool), 5, out), share


def test(d, mask, rule, length, seed):
    """Point means, bootstrap SE, one-sided p (mean > 0) and lower 95% bound for every score column."""
    g = d[mask].mean(axis=0)
    draws = block_bootstrap(d, mask, length, rule.replicates, np.random.default_rng(seed))
    centred = draws - draws.mean(axis=0)
    p = ((centred >= g).sum(axis=0) + 1) / (rule.replicates + 1)
    return g, draws, p, g - np.quantile(centred, .95, axis=0)


def classify(losses, rule=Rule(), lengths=(5, 10, 20, 40)):
    columns = score_columns()
    rows, tests = [], []
    for (subject, window, session), frame in losses.groupby(['subject', 'window_id', 'session_id'], sort=False):
        frame = frame.sort_values('source_trial_index')
        mask = frame.evaluated.to_numpy(bool)
        d = trial_scores(frame).to_numpy(float, copy=True)
        d[~mask] = 0.
        record = dict(subject=subject, window_id=window, session_id=session, n_scored_trials=int(mask.sum()))
        by_length = {}
        for length in lengths:
            g, draws, p, lower = test(d, mask, rule, length, session_seed(session, length))
            by_length[length] = (g, draws, p)
            for j, column in enumerate(columns):
                tests.append(dict(subject=subject, session_id=session, score=column, block_length=length, estimate=g[j],
                                  bootstrap_se=draws[:, j].std(ddof=1), lower_95_one_sided=lower[j], p_raw=p[j]))
        g, draws, p = by_length[rule.block_length]
        idx = {c: j for j, c in enumerate(columns)}
        shap = np.array([g[idx[f'shapley_{k}']] for k in COMPONENTS])
        p_shap = holm([p[idx[f'shapley_{k}']] for k in COMPONENTS])
        supported = (p_shap < rule.alpha) & (shap >= rule.floor)
        history_supported = p[idx['history_total']] < rule.alpha
        code, share = label(shap, supported, history_supported, rule)
        code = int(code)
        rshap = draws[:, [idx[f'shapley_{k}'] for k in COMPONENTS]]
        rcode, _ = label(rshap, np.broadcast_to(supported, rshap.shape), np.full(len(rshap), history_supported), rule)
        for L in lengths:
            gl, _, pl = by_length[L]
            sl = np.array([gl[idx[f'shapley_{k}']] for k in COMPONENTS])
            ph = holm([pl[idx[f'shapley_{k}']] for k in COMPONENTS])
            record[f'label_block_length_{L}'] = int(label(sl, (ph < rule.alpha) & (sl >= rule.floor), pl[idx['history_total']] < rule.alpha, rule)[0])
        record.update(**{c: g[idx[c]] for c in columns}, **{f'p_{c}': p[idx[c]] for c in columns},
                      **{f'p_holm_shapley_{k}': p_shap[i] for i, k in enumerate(COMPONENTS)},
                      **{f'supported_{k}': bool(supported[i]) for i, k in enumerate(COMPONENTS)},
                      **{f'share_{k}': share[i] for i, k in enumerate(COMPONENTS)},
                      history_supported=bool(history_supported), history_label=code, history_group=GROUPS[code],
                      label_stability=float(np.mean(rcode == code)))
        record['interaction_last_in_minus_shapley_' + 'sum'] = float(sum(record[f'last_in_{k}'] - record[f'shapley_{k}'] for k in COMPONENTS))
        rows.append(record)
    labels = pd.DataFrame(rows)
    labels['confidence'] = np.where(labels.label_stability >= .8, 'confident', 'boundary')
    tests = pd.DataFrame(tests)
    primary = tests.block_length.eq(rule.block_length)
    tests['p_bh_cohort'] = np.nan
    for score, part in tests[primary].groupby('score'):
        tests.loc[part.index, 'p_bh_cohort'] = bh(part.p_raw.to_numpy())
    return labels, tests


def threshold_grid(labels, rule=Rule(), dominances=(.5, .6, .7, .8), floors=(0., .0025, .005, .01)):
    shap = labels[[f'shapley_{k}' for k in COMPONENTS]].to_numpy()
    p = labels[[f'p_holm_shapley_{k}' for k in COMPONENTS]].to_numpy()
    rows = []
    for dom in dominances:
        for floor in floors:
            r = Rule(dominance=dom, floor=floor)
            code, _ = label(shap, (p < rule.alpha) & (shap >= floor), labels.history_supported.to_numpy(), r)
            rows.append(dict(dominance=dom, floor=floor, **{GROUPS[c]: int(np.sum(code == c)) for c in GROUPS},
                             agreement_with_primary=float(np.mean(code == labels.history_label))))
    return pd.DataFrame(rows)


def split_half(losses, rule=Rule()):
    """Point-estimate labels from odd vs even task blocks (support = floor only; no test)."""
    rows = []
    for (subject, session), frame in losses.groupby(['subject', 'session_id'], sort=False):
        scores = trial_scores(frame)
        out = {}
        for half, keep in [('odd', frame.block_index.to_numpy() % 2 == 1), ('even', frame.block_index.to_numpy() % 2 == 0)]:
            m = frame.evaluated.to_numpy(bool) & keep
            if m.sum() < 30:
                out[half] = np.nan
                continue
            s = np.array([scores[f'shapley_{k}'].to_numpy()[m].mean() for k in COMPONENTS])
            out[half] = int(label(s, s >= rule.floor, scores.history_total.to_numpy()[m].mean() > rule.floor, rule)[0])
        rows.append(dict(subject=subject, session_id=session, label_odd=out['odd'], label_even=out['even']))
    return pd.DataFrame(rows)


def kappa(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep].astype(int), b[keep].astype(int)
    po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in np.union1d(a, b))
    return (float((po - pe) / (1 - pe)) if pe < 1 else np.nan), float(po), int(len(a))


def rule_dict(rule):
    return asdict(rule)
