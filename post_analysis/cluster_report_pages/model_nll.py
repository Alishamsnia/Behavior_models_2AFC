"""Per-session held-out NLL of the 20 Figure-25 models, with the Figure-25 model names.

Each sliding window has exactly one test session, so the window's test ALL_SESSIONS
row of split_and_session_metrics.csv is that session's mean held-out NLL (nats/trial),
the same number Figure 25 (extra_tools/fig25_pooled_20models.py) uses. All 20 models
are scored on the same trials in every session (checked here), so these values equal
the shared-trial NLLs the clustering runs use (checked by the callers).

Windows installed by forced_best_train_nll.py are included, as in Figure 25.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / 'results_sliding_window'
WORKFLOW = 'full_session_matched_v1'
FIG25_TABLE = REPO / 'results_post_analysis/expanded_model_comparison/pooled/model_comparison/fig25_pooled_mean_test_nll.csv'
MICE = ('MC06', 'MC07', 'MC08', 'YH24LG')
WINDOWS = {'MC06': 32, 'MC07': 30, 'MC08': 30, 'YH24LG': 36}

# (model_id, results directory, Figure-25 label), in the Figure-25 registry order:
# priors, sensory, sensory + priors, joint priors, sensory + joint priors.
MODELS = (
    ('pure_wsls', 'Pure_WSLS_v1', 'wslsSingle_lapse'),
    ('pure_action', 'Pure_action_v1', 'actionSingle_lapse'),
    ('extended_wsls', 'Extended_WSLS_v1', 'wslsHistory_lapse'),
    ('extended_action', 'Extended_action_v1', 'actionHistory_lapse'),
    ('pure_static', 'Pure_static_block_length_v1', 'learnRatio_learnStaticBlockSwitch_lapse'),
    ('pure_dynamic', 'Pure_dynamic_block_length_v1', 'learnRatio_learnDynamicBlockSwitch_lapse'),
    ('m0_sensory', 'M0_sensory_v1', 'sensory_lapse'),
    ('m1_previous_wsls_bias', 'M1_previous_wsls_bias_v1', 'sensory_wslsSingle_lapse'),
    ('m1_previous_action_bias', 'M1_previous_action_bias_v1', 'sensory_actionSingle_lapse'),
    ('m1_stimulus_kernel', 'M1_stimulus_kernel_v1', 'sensory_wslsHistory_lapse'),
    ('m1_action_kernel', 'M1_action_kernel_v1', 'sensory_actionHistory_lapse'),
    ('m2_static', 'M2_hmm_static_v1', 'sensory_learnRatio_learnStaticBlockSwitch_lapse'),
    ('m2_dynamic', 'M2_dynamic_block_length_v1', 'sensory_learnRatio_learnDynamicBlockSwitch_lapse'),
    ('m2_dynamic_wsls_bias', 'M2_dynamic_previous_wsls_bias_v1', 'sensory_learnRatio_learnDynamicBlockSwitch_wslsSingle_lapse'),
    ('m2_dynamic_repetition_bias', 'M2_dynamic_previous_action_bias_v1', 'sensory_learnRatio_learnDynamicBlockSwitch_actionSingle_lapse'),
    ('m5_pure_joint_dynamic_wslsHist_action_hist', 'M5_pure_joint_dynamic_wslsHist_action_hist',
     'actionHistory_wslsHistory_learnRatio_learnDynamicBlockSwitch'),
    ('m5_joint_dynamic_wslsHist_action_hist', 'M5_joint_dynamic_wslsHist_action_hist',
     'sensory_(actionHistory_wslsHistory_learnRatio_learnDynamicBlockSwitch)_lapse'),
    ('m5_joint_wslsHist_action_hist', 'M5_joint_wslsHist_action_hist', 'sensory_(actionHistory_wslsHistory)_lapse'),
    ('m5_joint_dynamic_action_hist', 'M5_joint_dynamic_action_hist', 'sensory_(actionHistory_learnRatio_learnDynamicBlockSwitch)_lapse'),
    ('m5_joint_dynamic_wslsHist', 'M5_joint_dynamic_wslsHist', 'sensory_(wslsHistory_learnRatio_learnDynamicBlockSwitch)_lapse'),
)
ALL = tuple(m for m, _, _ in MODELS)
DIRECTORY = {m: d for m, d, _ in MODELS}
LABEL = {m: label for m, _, label in MODELS}
BY_DIRECTORY = {d: m for m, d, _ in MODELS}

# The truncated comparison, in the order requested: dynamic, extended WSLS, extended
# action, sensory, sensory + dynamic, sensory + action history, sensory + WSLS history,
# then every joint (M5) model.
SELECTED = (
    'pure_dynamic', 'extended_wsls', 'extended_action', 'm0_sensory',
    'm2_dynamic', 'm1_action_kernel', 'm1_stimulus_kernel',
    'm5_pure_joint_dynamic_wslsHist_action_hist', 'm5_joint_dynamic_wslsHist_action_hist',
    'm5_joint_wslsHist_action_hist', 'm5_joint_dynamic_action_hist', 'm5_joint_dynamic_wslsHist',
)
assert len(ALL) == 20 and len(set(ALL)) == 20 and set(SELECTED) <= set(ALL)


@dataclass(frozen=True)
class Registry:
    """A Figure-25 model set: models (model_id, directory, label), mice, windows per mouse, the
    Figure-25 mean-NLL table the per-session values must reproduce, and the 'selected' subset."""
    models: tuple
    mice: tuple
    windows: dict
    fig25_table: Path
    selected: tuple

    @property
    def all(self):
        return tuple(m for m, _, _ in self.models)

    @property
    def label(self):
        return {m: label for m, _, label in self.models}

    @property
    def by_directory(self):
        return {d: m for m, d, _ in self.models}


DEFAULT = Registry(MODELS, MICE, WINDOWS, FIG25_TABLE, SELECTED)

# Six mice, 22 models: the registry of extra_tools/fig25_pooled_6mice.py, in its order. The two M2
# dynamic single-trial-bias models are not in it (not fitted for MC16); added are the internal-bias-only
# model, the kappa = 1 sensory model, the WSLS two-rates model and the full M5 model with kappa = 1.
_EXTRA = {
    'pure_bias': ('Pure_bias_v1', 'internalBias_lapse'),
    'extended_wsls_two_rates': ('Extended_WSLS_two_rates_v1', 'wslsHistory_winLossRates_lapse'),
    'm0_sensory_kappa_fixed_1': ('M0_sensory_v1_kappa_fixed_1', 'sensory_noInternalBias_lapse'),
    'm5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1': (
        'M5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1',
        'sensory_(actionHistory_wslsHistory_learnRatio_learnDynamicBlockSwitch)_noInternalBias_lapse'),
}
_ORDER_22 = (
    'pure_bias', 'pure_wsls', 'pure_action', 'extended_wsls', 'extended_wsls_two_rates', 'extended_action',
    'pure_static', 'pure_dynamic', 'm0_sensory', 'm0_sensory_kappa_fixed_1', 'm1_previous_wsls_bias',
    'm1_previous_action_bias', 'm1_stimulus_kernel', 'm1_action_kernel', 'm2_static', 'm2_dynamic',
    'm5_pure_joint_dynamic_wslsHist_action_hist', 'm5_joint_dynamic_wslsHist_action_hist',
    'm5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1', 'm5_joint_wslsHist_action_hist',
    'm5_joint_dynamic_action_hist', 'm5_joint_dynamic_wslsHist',
)
_SPEC = {m: (d, label) for m, d, label in MODELS} | _EXTRA
MODELS_22 = tuple((m, *_SPEC[m]) for m in _ORDER_22)
# The selected panel of the 4-mouse report plus the internal-bias-only model (first, as in Figure 25)
# and the full M5 model without internal bias (next to the full model, as in Figure 25).
SELECTED_22 = ('pure_bias', *SELECTED[:9], 'm5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1', *SELECTED[9:])
assert SELECTED[8] == 'm5_joint_dynamic_wslsHist_action_hist'
SIX_MICE = Registry(
    MODELS_22, ('MC06', 'MC07', 'MC08', 'YH24LG', 'MC16', 'MC17'),
    {'MC06': 32, 'MC07': 30, 'MC08': 30, 'YH24LG': 36, 'MC16': 66, 'MC17': 10},
    REPO / 'results_post_analysis/expanded_model_comparison/pooled/model_comparison/fig25_pooled_6mice_22models_mean_test_nll.csv',
    SELECTED_22)
assert len(SIX_MICE.all) == 22 and len(set(SIX_MICE.all)) == 22 and set(SIX_MICE.selected) <= set(SIX_MICE.all)


def _window_row(folder):
    manifest = json.loads((folder / 'window_manifest.json').read_text())
    forced = (folder / 'NOT_STANDARD_WINDOW_forced_best_training_nll.txt').is_file()
    if manifest.get('status') != 'complete' and not forced:
        raise ValueError(f'{folder}: window not complete')
    metrics = pd.read_csv(folder / 'split_and_session_metrics.csv', float_precision='round_trip')
    test = metrics[metrics.split_role.eq('test')]
    pooled = test[test.session_id.eq('ALL_SESSIONS')]
    session = test[test.session_id.ne('ALL_SESSIONS')]
    if len(pooled) != 1 or len(session) != 1 or str(session.session_id.iloc[0]) != str(manifest['test_session_id']):
        raise ValueError(f'{folder}: expected one test session')
    return dict(window_id=int(manifest['window_id']), session_id=manifest['test_session_id'],
                nll=float(pooled.mean_nll.iloc[0]), n_trials=int(pooled.valid_trial_count.iloc[0]), forced=forced)


def session_nll(results=RESULTS, registry=DEFAULT):
    """Long table: subject, window_id, session_id, model_id, label, nll, n_trials, forced."""
    rows = []
    for model, directory, label in registry.models:
        for mouse in registry.mice:
            folders = [p for p in sorted((Path(results) / directory / mouse / WORKFLOW).glob('window_*')) if p.is_dir()]
            if len(folders) != registry.windows[mouse]:
                raise ValueError(f'{directory}/{mouse}: {len(folders)} windows, expected {registry.windows[mouse]}')
            for folder in folders:
                rows.append(dict(subject=mouse, model_id=model, label=label, **_window_row(folder)))
    table = pd.DataFrame(rows)
    counts = table.pivot_table(index=['subject', 'window_id'], columns='model_id', values='n_trials')
    if counts.nunique(axis=1).ne(1).any():
        raise ValueError(f'The {len(registry.models)} models are not scored on the same trials in every session')
    _check_against_figure25(table, registry)
    return table


def _check_against_figure25(table, registry=DEFAULT):
    """Labels and per-mouse / pooled equal-session means must reproduce the Figure-25 table."""
    reference = pd.read_csv(registry.fig25_table).set_index('model_id')
    if set(reference.index) != set(registry.all):
        raise ValueError('Figure-25 model set differs from this registry')
    labels = registry.label
    for model in registry.all:
        if reference.loc[model, 'model_label'] != labels[model]:
            raise ValueError(f'{model}: label differs from Figure 25')
        own = table[table.model_id.eq(model)]
        per_mouse = own.groupby('subject').nll.mean()
        for mouse in registry.mice:
            np.testing.assert_allclose(per_mouse[mouse], reference.loc[model, mouse], rtol=0, atol=1e-12, err_msg=model)
        np.testing.assert_allclose(own.nll.mean(),reference.loc[model, 'pooled_equal_session'], rtol=0, atol=1e-12, err_msg=model)


def wide(table, registry=DEFAULT):
    """One row per (subject, window_id, session_id); one NLL column per model_id."""
    return table.pivot_table(index=['subject', 'window_id', 'session_id'], columns='model_id',
                             values='nll').reset_index()[['subject', 'window_id', 'session_id', *registry.all]]


def aligned(raw, table=None, registry=DEFAULT):
    """Matrix (len(raw) x n_models) in raw's row order; raw needs subject, window_id, session_id."""
    table = session_nll(registry=registry) if table is None else table
    merged = raw[['subject', 'window_id', 'session_id']].astype({'session_id': str}).merge(
        wide(table, registry).astype({'session_id': str}), on=['subject', 'window_id', 'session_id'],
        how='left', validate='one_to_one')
    if merged[list(registry.all)].isna().any().any():
        raise ValueError('Some clustering sessions have no Figure-25 NLL')
    return merged[list(registry.all)]
