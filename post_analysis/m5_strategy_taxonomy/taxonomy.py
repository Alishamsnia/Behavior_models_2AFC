"""Session-level inference and fixed-threshold labels.

Each session is labelled from its own trials only, so labels never change when
other sessions are added or removed. Cohort-wide BH is reported as an annotation
and is never used for a label decision.
"""
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

MECHANISMS = ('sensory', 'action_history_total', 'wsls_history_total', 'dynamic_context_total')
SHORT = ('sensory', 'action', 'wsls', 'dynamic')
FULL = 'M5_joint_dynamic_wslsHist_action_hist'
REDUCED = ('M5_pure_joint_dynamic_wslsHist_action_hist', 'M5_joint_dynamic_wslsHist',
           'M5_joint_dynamic_action_hist', 'M5_joint_wslsHist_action_hist')
GROUPS = {0: 'Weak', 1: 'Sensory-dominant', 2: 'Mixed', 3: 'Action-dominant'}
EPSILON = 1e-12
SEED = 20261122


@dataclass(frozen=True)
class Rule:
    q_sensory: float = .80      # q >= this -> Sensory-dominant
    q_action: float = .40       # q <= this -> Action-dominant
    alpha: float = .05          # session-local Holm across the four mechanisms
    tag_magnitude: float = .005  # nats/trial
    tag_share: float = .05      # share of total positive gain
    block_length: int = 10
    replicates: int = 10000


def session_differences(paired):
    """Signed per-trial gains on the original timeline; mask marks the shared five-model trials."""
    sessions = []
    for (subject, session), g in paired.groupby(['subject', 'session_id'], sort=False):
        g = g.sort_values('source_trial_index')
        if not g.source_trial_index.is_monotonic_increasing or g.source_trial_index.duplicated().any():
            raise ValueError(f'Unordered timeline: {session}')
        mask = g.common_evaluated.to_numpy(bool)
        full = g['loss__'+FULL].to_numpy(float)
        d = np.column_stack([g['loss__'+m].to_numpy(float) - full for m in REDUCED])
        d[~mask] = 0.
        if not np.isfinite(d[mask]).all():
            raise ValueError(f'Non-finite paired loss: {session}')
        sessions.append(dict(subject=subject, session_id=session, d=d, mask=mask,
                             block=g.block_index.to_numpy(), n_timeline=len(g), n_common=int(mask.sum())))
    return sessions


def block_bootstrap(d, mask, length, replicates, rng):
    """Moving-block bootstrap of masked means for all four mechanisms jointly.

    Blocks are drawn on the original timeline (masked trials keep their spacing)
    and the same draws are shared by every mechanism. Returns replicate means
    with shape (replicates, 4).
    """
    n = len(mask)
    length = min(length, n)
    starts = n - length + 1
    cs = np.vstack([np.zeros((1, 4)), np.cumsum(d, axis=0)])
    cm = np.concatenate([[0], np.cumsum(mask)])
    block_sum = cs[length:length+starts] - cs[:starts]
    block_mask = cm[length:length+starts] - cm[:starts]
    nb = int(np.ceil(n / length))
    out = np.empty((replicates, 4))
    for lo in range(0, replicates, 2000):
        hi = min(replicates, lo+2000)
        pick = rng.integers(0, starts, size=(hi-lo, nb))
        total = block_mask[pick].sum(axis=1)
        if (total == 0).any():
            raise ValueError('Bootstrap replicate without evaluated trials')
        out[lo:hi] = block_sum[pick].sum(axis=1) / total[:, None]
    return out


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p, kind='stable')
    adjusted = np.minimum(1, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    result = np.empty_like(p)
    result[order] = adjusted
    return result


def stage1(sensory_pos, action_pos, supported, rule):
    """Weak (0) unless sensory or action is supported; then fixed cuts on q."""
    total = sensory_pos + action_pos
    q = np.divide(sensory_pos, total, out=np.full(np.shape(total), np.nan, float), where=total > 0)
    label = np.where(q >= rule.q_sensory, 1, np.where(q <= rule.q_action, 3, 2))
    return np.where(supported & np.isfinite(q), label, 0), q


def classify(sessions, rule=Rule(), lengths=(5, 10, 20, 40)):
    """Per-session tests, labels, tags and bootstrap label stability."""
    rows, tests, stability = [], [], []
    for index, s in enumerate(sessions):
        d, mask = s['d'], s['mask']
        g = d[mask].mean(axis=0)
        record = dict(subject=s['subject'], session_id=s['session_id'], n_common_trials=s['n_common'],
                      n_timeline_trials=s['n_timeline'])
        p_by_length = {}
        for length in lengths:
            draws = block_bootstrap(d, mask, length, rule.replicates, np.random.default_rng(SEED + index))
            centred = draws - draws.mean(axis=0)
            # One-sided H0: mean gain <= 0, null distribution from the centred bootstrap.
            exceed = (centred >= g).sum(axis=0)
            p = (exceed + 1) / (rule.replicates + 1)
            p_by_length[length] = p
            for k, name in enumerate(SHORT):
                tests.append(dict(subject=s['subject'], session_id=s['session_id'], mechanism=name, block_length=length,
                                  gain=g[k], bootstrap_se=draws[:, k].std(ddof=1),
                                  lower_95_one_sided=g[k] - np.quantile(centred[:, k], .95),
                                  p_raw=p[k]))
            if length == rule.block_length:
                primary = draws
        p = p_by_length[rule.block_length]
        p_holm = holm(p)
        positive = np.maximum(g, 0)
        share = positive / (positive.sum() + EPSILON)
        significant = p_holm < rule.alpha
        label, q = stage1(positive[0], positive[1], significant[0] | significant[1], rule)
        tags = {name: bool(significant[k] and positive[k] >= rule.tag_magnitude and share[k] >= rule.tag_share)
                for k, name in [(2, 'wsls'), (3, 'dynamic')]}
        # Stability: Stage-1 cuts and tag floors re-applied to each replicate; the
        # significance gate is the session's observed test (not re-tested per replicate).
        rp = np.maximum(primary, 0)
        rlabel, _ = stage1(rp[:, 0], rp[:, 1], np.full(len(rp), bool(significant[0] | significant[1])), rule)
        rshare = rp / (rp.sum(axis=1, keepdims=True) + EPSILON)
        for c in range(4):
            record[f'bootstrap_fraction_{GROUPS[c].lower().replace("-", "_")}'] = float(np.mean(rlabel == c))
        record.update(
            **{f'g_{n}': g[k] for k, n in enumerate(SHORT)},
            **{f'g_positive_{n}': positive[k] for k, n in enumerate(SHORT)},
            **{f'share_{n}': share[k] for k, n in enumerate(SHORT)},
            **{f'p_{n}': p[k] for k, n in enumerate(SHORT)},
            **{f'p_holm_{n}': p_holm[k] for k, n in enumerate(SHORT)},
            **{f'significant_{n}': bool(significant[k]) for k, n in enumerate(SHORT)},
            q_sensory_vs_action=float(q), theta_deg=float(np.degrees(np.arctan2(positive[1], positive[0]))),
            cluster_label=int(label), group=GROUPS[int(label)],
            tag_dynamic=tags['dynamic'], tag_wsls=tags['wsls'],
            label_stability=float(np.mean(rlabel == label)),
            tag_dynamic_stability=float(np.mean((rp[:, 3] >= rule.tag_magnitude) & (rshare[:, 3] >= rule.tag_share))) if tags['dynamic'] else np.nan,
            tag_wsls_stability=float(np.mean((rp[:, 2] >= rule.tag_magnitude) & (rshare[:, 2] >= rule.tag_share))) if tags['wsls'] else np.nan,
            **{f'label_block_length_{L}': int(stage1(positive[0], positive[1],
                                                      bool((holm(p_by_length[L]) < rule.alpha)[:2].any()), rule)[0])
               for L in lengths})
        record['full_label'] = record['group'] + ('+Dynamic' if tags['dynamic'] else '') + ('+WSLS' if tags['wsls'] else '')
        rows.append(record)
    labels = pd.DataFrame(rows)
    labels['confidence'] = np.where(labels.label_stability >= .8, 'confident', 'boundary')
    tests = pd.DataFrame(tests)
    # Cohort-wide BH annotation (primary block length), never used for labels.
    primary = tests.block_length.eq(rule.block_length)
    tests['p_bh_cohort'] = np.nan
    tests.loc[primary, 'p_bh_cohort'] = false_discovery_control(tests.loc[primary, 'p_raw'], method='bh')
    for name in SHORT:
        part = tests[primary & tests.mechanism.eq(name)].set_index('session_id').p_bh_cohort
        labels[f'p_bh_cohort_{name}'] = labels.session_id.map(part)
    return labels, tests


def threshold_grid(labels, highs=(.7, .75, .8, .85, .9), lows=(.3, .35, .4, .45, .5)):
    rows = []
    supported = labels.significant_sensory | labels.significant_action
    for hi in highs:
        for lo in lows:
            lab, _ = stage1(labels.g_positive_sensory.to_numpy(), labels.g_positive_action.to_numpy(),
                            supported.to_numpy(), Rule(q_sensory=hi, q_action=lo))
            rows.append(dict(q_sensory=hi, q_action=lo, **{GROUPS[c]: int(np.sum(lab == c)) for c in range(4)},
                             agreement_with_primary=float(np.mean(lab == labels.cluster_label))))
    return pd.DataFrame(rows)


def original_rule(labels, sensory=.8, action=.6):
    """The four-mechanism-share version of Stage 1, for comparison only."""
    s, a = labels.share_sensory, labels.share_action
    return np.where(s >= sensory, 1, np.where(a >= action, 3, 2))


def split_half(sessions, rule=Rule()):
    """Point-estimate Stage-1 labels from odd vs even task blocks of each session."""
    rows = []
    for s in sessions:
        out = {}
        for half, keep in [('odd', s['block'] % 2 == 1), ('even', s['block'] % 2 == 0)]:
            m = s['mask'] & keep
            if m.sum() < 30:
                out[half] = (np.nan, np.nan)
                continue
            g = np.maximum(s['d'][m].mean(axis=0), 0)
            lab, q = stage1(g[0], g[1], True, rule)
            out[half] = (int(lab), float(q))
        rows.append(dict(subject=s['subject'], session_id=s['session_id'],
                         label_odd=out['odd'][0], label_even=out['even'][0], q_odd=out['odd'][1], q_even=out['even'][1]))
    return pd.DataFrame(rows)


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    keep = np.isfinite(a.astype(float)) & np.isfinite(b.astype(float))
    a, b = a[keep].astype(int), b[keep].astype(int)
    cats = np.union1d(a, b)
    po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else np.nan, float(po), int(len(a))


def rule_dict(rule):
    return asdict(rule)
