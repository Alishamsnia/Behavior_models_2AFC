"""Two session groups: dynamic-context sessions and a matched comparison (no refits; saved held-out results only).

Group 1, dynamic sessions: all three hold (every cut at zero)
  1. g_dynamic > g_action       single models fitted alone: dynamic context predicts the held-out session better
                                than action history (gain over chance, ln 2 - L);
  2. m5_dynamic > 0             the full joint M5 model predicts better WITH dynamic context than without it,
                                i.e. dynamic adds information beyond action + WSLS history (L(no dynamic) - L(full));
  3. model signature > 0        the session's own fitted M5 dynamic component predicts switch expectation:
                                Delta = P_full(correct) - P_noDynamic(correct) on C-C-R-C sequences; signature =
                                [late - early Delta on the rare trial] - [late - early Delta on the common after it].

Group 2, matched comparison: sessions with m5_dynamic <= 0 (the joint model finds no dynamic contribution), one per
dynamic session, chosen by optimal 1:1 matching (Hungarian, Mahalanobis distance) on single-model sensory and
action-history gains.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from post_analysis.cluster_report_pages import runs

SINGLE = runs.CLUSTERING/'sliding_window_pattern_exploration_chance_anchored_rowl2_kmeans_five_single_models_6mice'
M5 = runs.CLUSTERING/'sliding_window_pattern_exploration_zero_anchored_rowl2_kmeans_five_features_m5_6mice'
FEATURES = ['sensory', 'action_history_total', 'wsls_history_total', 'dynamic_context_total', 'internal_bias']
M5_FULL = 'M5_joint_dynamic_wslsHist_action_hist'
M5_NODYN = 'M5_joint_wslsHist_action_hist'
EARLY_MAX, LATE_MIN = 10, 16          # block positions: early = 3..10, late = 16+ (biased blocks end ~26-33)
GROUP_NAMES = {1: 'Dynamic sessions', 2: 'Matched comparison'}


def _sequences(trials):
    """C-C-R-C sequences in biased blocks (non-warm-up, formal block starts, no position cap)."""
    rows = []
    for sid, g in trials.groupby('session_id', sort=False):
        g = g[(g.warm_up == 0) & g.true_block.isin(['S', 'L'])].sort_values('source_trial_index').reset_index(drop=True)
        if len(g) < 5:
            continue
        blk, rare, src = g.true_block.to_numpy(), g.is_rare.to_numpy(bool), g.source_trial_index.to_numpy()
        correct = g.correct.to_numpy(float)
        starts = [0] + list(np.flatnonzero((blk[1:] != blk[:-1]) | (np.diff(src) != 1)) + 1)
        for lo, hi in zip(starts, starts[1:] + [len(g)]):
            for a in range(lo + 2, hi - 1):
                if rare[a - 2:a + 2].tolist() == [False, False, True, False] and np.isfinite(correct[a - 1:a + 2]).all():
                    for trace, off in (('pre', -1), ('rare', 0), ('post', 1)):
                        rows.append(dict(session_id=sid, position=a - lo + 1, trace=trace, correct=correct[a + off],
                                         d=g.d.iloc[a + off], p_full=g.p_full.iloc[a + off], p_nodyn=g.p_nodyn.iloc[a + off]))
    return pd.DataFrame(rows)


def model_signature(trials, losses):
    """Per-session late-minus-early of the M5 dynamic effect on rare and on common-after-rare trials."""
    t = trials.merge(losses[['session_id', 'trial_index', f'loss__{M5_FULL}', f'loss__{M5_NODYN}']],
                     on=['session_id', 'trial_index'], how='left', validate='one_to_one')
    pc = {}
    for name, model in (('full', M5_FULL), ('nodyn', M5_NODYN)):
        p = np.exp(-t[f'loss__{model}'])                       # P(observed choice)
        pc[name] = np.where(t.correct == 1, p, np.where(t.correct == 0, 1 - p, np.nan))   # model P(correct choice)
    t['d'] = pc['full'] - pc['nodyn']
    t['p_full'], t['p_nodyn'] = pc['full'], pc['nodyn']
    s = _sequences(t)
    full = s.copy()
    s['phase'] = np.where(s.position <= EARLY_MAX, 'early', np.where(s.position >= LATE_MIN, 'late', 'mid'))
    s = s[s.phase != 'mid']
    out = {}
    for col, tag in (('d', 'model'), ('correct', 'observed')):
        for tr in ('rare', 'post'):
            p = s[s.trace == tr].groupby(['session_id', 'phase'])[col].mean().unstack()
            out[f'{tag}_{tr}_late_minus_early'] = p.get('late') - p.get('early')
    out = pd.DataFrame(out)
    out['model_signature'] = out.model_rare_late_minus_early - out.model_post_late_minus_early
    return out, full


def _match(table, treated, pool, cols):
    a, b = table.loc[treated, cols].to_numpy(float), table.loc[pool, cols].to_numpy(float)
    inv = np.linalg.pinv(np.cov(np.r_[a, b].T))
    diff = a[:, None, :] - b[None, :, :]
    dist = np.sqrt(np.einsum('ijk,kl,ijl->ij', diff, inv, diff))
    r, c = linear_sum_assignment(dist)
    return [pool[j] for j in c[np.argsort(r)]], dist[r, c][np.argsort(r)]


def select():
    """Return (session table aligned with the single run's raw rows, labels array 0/1/2, sequence table)."""
    raw = pd.read_csv(SINGLE/'01_clustering_input/window_metrics_parameters.csv')
    sg = pd.read_csv(SINGLE/'01_clustering_input/signed_feature_values.csv')
    mg = pd.read_csv(M5/'01_clustering_input/signed_feature_values.csv')
    runs._same_rows(raw, sg, mg, pd.read_csv(M5/'01_clustering_input/window_metrics_parameters.csv'))
    table = raw[runs.IDS].copy().set_index('session_id', drop=False)
    for f in FEATURES:
        table['single_' + f] = sg[f].to_numpy()
        table['m5_' + f] = mg[f].to_numpy()
    trials = pd.read_csv(SINGLE/'06_audit/reaction_time_trials.csv')
    losses = pd.read_csv(M5/'06_audit/paired_test_trial_losses.csv')
    sig, seq = model_signature(trials, losses)
    table = table.join(sig)
    table['c1_dynamic_beats_action'] = table.single_dynamic_context_total > table.single_action_history_total
    table['c2_m5_dynamic_positive'] = table.m5_dynamic_context_total > 0
    table['c3_model_signature_positive'] = table.model_signature > 0          # NaN (no early or late support) -> False
    g1 = table.index[table.c1_dynamic_beats_action & table.c2_m5_dynamic_positive & table.c3_model_signature_positive]
    pool = [s for s in table.index[table.m5_dynamic_context_total <= 0] if s not in set(g1)]
    g2, dist = _match(table, list(g1), pool, ['single_sensory', 'single_action_history_total'])
    table['group'] = 0
    table.loc[g1, 'group'] = 1
    table.loc[g2, 'group'] = 2
    table['matched_partner'] = ''
    table.loc[g1, 'matched_partner'] = g2
    table.loc[g2, 'matched_partner'] = list(g1)
    table['match_distance'] = np.nan
    table.loc[g1, 'match_distance'] = dist
    table.loc[g2, 'match_distance'] = dist
    return table.reset_index(drop=True), table.group.to_numpy(), seq


def balance(table):
    """Standardized mean differences (group 1 - group 2) for every gain of both models."""
    rows = []
    for col in [c for c in table.columns if c.startswith(('single_', 'm5_'))]:
        a, b = table.loc[table.group == 1, col], table.loc[table.group == 2, col]
        rows.append(dict(feature=col, dynamic_mean=a.mean(), matched_mean=b.mean(),
                         smd=(a.mean() - b.mean())/np.sqrt((a.var() + b.var())/2)))
    return pd.DataFrame(rows)
