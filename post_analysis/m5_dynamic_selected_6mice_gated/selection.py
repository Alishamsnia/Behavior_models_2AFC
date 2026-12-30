"""Sensory-gated dynamic-context selection (tiers E1-E4), six M5 mice.

Every session is first gated on its held-out test sensory gain, g_S = L(M5 without sensory) - L(M5):
  gate      g_S >= 0.05 nats/trial          (sessions failing it: label 0, 'Not sensory-guided', excluded)
Among gated sessions, groups 1 = D (selected), 2 = A0 (active, not selected), 3 = I (inactive, w_dyn <= 0.001):
  E1  val_dynamic_gain > 0 and test_dynamic_gain > 0          (validation replicates the test sign)
  E2  test_boot_lo95 > 0                                      (95% whole-block bootstrap interval above zero)
  E3  E1 and E2
  E4  E3 and m2_static_minus_dynamic_test > 0                 (block-age model beats the static HMM on the test session)
Convergence is reported, not required. Inputs are the published six-mouse version3-rule session table
(dynamic_context_selected_sessions_m5_6mice/00_selection/session_selection_table.csv), read only.

Importing this module registers E1-E4 in post_analysis.m5_dynamic_selected.naming (in memory only) and
extends the relabel rules with 'Unresolved' -> 'Not sensory-guided', so the renderer's 'dynamic' hooks work.
"""
import json
import re

import numpy as np
import pandas as pd

from post_analysis.m5_dynamic_selected import naming, relabel
from post_analysis.m5_dynamic_selected import selection as v3
from post_analysis.m5_unit_l2_kmeans_five_features_6mice.data import COUNTS, IDS

GATE = 0.05                      # nats/trial, held-out test sensory gain
EXCLUDED = 'Not sensory-guided'
VARIANTS = [
    ('E1', 'validation and test dynamic gain both > 0',
     'sensory_gated_validation_and_test_dynamic_gain_above_zero', 'E1: val & test gain > 0'),
    ('E2', 'test dynamic gain 95% block-bootstrap lower bound > 0',
     'sensory_gated_test_dynamic_gain_bootstrap_ci_above_zero', 'E2: test CI > 0'),
    ('E3', 'E1 and E2',
     'sensory_gated_validation_test_and_bootstrap_ci_above_zero', 'E3: E1 & E2'),
    ('E4', 'E3 and M2 static - M2 dynamic test NLL > 0',
     'sensory_gated_e3_and_m2_block_age_beats_static', 'E4: E3 & M2 dyn > static'),
]
VARIANT_IDS = [v[0] for v in VARIANTS]
DESCRIPTION = {v: f'sensory gain >= {GATE:g} nats/trial; {d}' for v, d, _, _ in VARIANTS}

naming.FOLDERS.update({v: f for v, _, f, _ in VARIANTS})
naming.TITLES.update({v: f'Sensory-gated {v} (sensory gain >= {GATE:g}): {d}' for v, d, _, _ in VARIANTS})
naming.TICKS.update({v: t for v, _, _, t in VARIANTS})

_rules = relabel.rules
if not getattr(_rules, '_gated', False):
    def rules(vid):
        return _rules(vid) + [(re.compile(r'\bUnresolved\b'), EXCLUDED)]
    rules._gated = True
    relabel.rules = rules


def rule(t, vid):
    e1 = t.val_dynamic_gain.gt(0) & t.test_dynamic_gain.gt(0)
    e2 = t.test_boot_lo95.gt(0)
    e3 = e1 & e2
    return {'E1': e1, 'E2': e2, 'E3': e3, 'E4': e3 & t.m2_static_minus_dynamic_test.gt(0)}[vid]


def assign_groups(source):
    keep = [*IDS, 'weight_dynamic', 'active_dynamic', 'val_dynamic_gain', 'val_sensory_gain', 'test_dynamic_gain',
            'test_sensory_gain', 'test_ratio_dynamic_to_sensory', 'converged_full', 'converged_no_dynamic', 'converged_both',
            'test_n_blocks', 'test_n_trials', 'test_boot_lo95', 'test_boot_hi95', 'test_boot_fraction_le0',
            'm2_static_minus_dynamic_test', 'group_A4']
    t = source[keep].rename(columns={'group_A4': 'version3_group_A4'}).copy()
    t['sensory_gate'] = t.test_sensory_gain.ge(GATE)
    for vid in VARIANT_IDS:
        sel = t.sensory_gate & t.active_dynamic & rule(t, vid)
        t[f'selected_{vid}'] = sel
        t[f'group_{vid}'] = np.select([~t.sensory_gate, ~t.active_dynamic, sel], [0, 3, 1], 2).astype(int)
    return t


GROUP_LABEL = {0: EXCLUDED, 1: 'D', 2: 'A0', 3: 'I'}


def counts(t):
    rows = []
    for vid in VARIANT_IDS:
        for g, name in GROUP_LABEL.items():
            m = t[f'group_{vid}'].eq(g)
            row = dict(variant=vid, group=name, n_sessions=int(m.sum()), rule=DESCRIPTION[vid])
            row.update({s: int((m & t.subject.eq(s)).sum()) for s in COUNTS})
            row.update(n_mice=int(t.loc[m, 'subject'].nunique()), n_converged_both=int((m & t.converged_both).sum()),
                       median_test_dynamic_gain=t.loc[m, 'test_dynamic_gain'].median(),
                       median_test_sensory_gain=t.loc[m, 'test_sensory_gain'].median(),
                       median_val_dynamic_gain=t.loc[m, 'val_dynamic_gain'].median(),
                       median_m2_static_minus_dynamic=t.loc[m, 'm2_static_minus_dynamic_test'].median())
            rows.append(row)
    return pd.DataFrame(rows)


def overlap(t):
    """Cross-table of each tier's groups against the version3-rule A4 groups (1 = D, 2 = A0, 3 = I)."""
    rows = []
    for vid in VARIANT_IDS:
        x = pd.crosstab(t[f'group_{vid}'].map(GROUP_LABEL), t.version3_group_A4.map(GROUP_LABEL))
        for g, r in x.iterrows():
            rows.append(dict(variant=vid, group=g, **{f'A4_{c}': int(v) for c, v in r.items()}))
    return pd.DataFrame(rows).fillna(0)


def rules_json():
    return json.dumps(dict(
        sensory_gate=f'test_sensory_gain >= {GATE} nats/trial (fails -> label 0, {EXCLUDED}, excluded from all group pages)',
        active_dynamic=f'weight_dynamic > {v3.ACTIVE}',
        groups={'0': EXCLUDED, '1': 'D = gated, active and tier rule satisfied', '2': 'A0 = gated, active, tier rule not satisfied',
                '3': 'I = gated, dynamic weight <= 0.001'},
        tiers={v: DESCRIPTION[v] for v in VARIANT_IDS},
        definitions=dict(test_dynamic_gain='NLL(M5 without dynamic) - NLL(M5), held-out test session',
                         val_dynamic_gain='same contrast on the validation split of the window',
                         test_boot_lo95=f'whole-block bootstrap of paired test trial differences ({v3.BOOTSTRAP_DRAWS} draws, seed {v3.SEED})',
                         m2_static_minus_dynamic_test='M2_hmm_static minus M2_dynamic mean test NLL (blank = not fitted -> not selected)'),
        convergence='reported (converged_both), not required',
        behaviour='opto-stimulated trials (opto_tag > 0) are masked from every behaviour page; selection uses fits that include them',
        source='dynamic_context_selected_sessions_m5_6mice/00_selection/session_selection_table.csv (read only)', cohort=COUNTS),
        indent=2) + '\n'
