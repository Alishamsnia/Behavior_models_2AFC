"""Run adapter for the shared 10-page K-report renderer (post_analysis.cluster_report_pages.render).

Built from the saved inputs of this run (like cluster_report_pages.runs.m5_run for version3), so a
K-report can be re-rendered without reloading the fits. Same pages, layout and wording as the
version3 unit-L2 reports, with seven gain columns, six mice and on page 4 the 6-mouse / 22-model Figure-25
set plus the two lapse-removed full M5 models (24 models; the selected panel of the five-feature run plus
those two, next to the full M5 model).
"""
import numpy as np
import pandas as pd

from post_analysis.cluster_report_pages import model_nll, pages, runs
from post_analysis.cluster_report_pages.strategy_distribution_page import strategy_distribution_page
from . import core, data, methods, plots

NAME = 'sliding_window_pattern_exploration_zero_anchored_rowl2_kmeans_seven_features_m5_6mice'
DEFAULT_OUT = runs.CLUSTERING / NAME
BASE = model_nll.SIX_MICE
# The two lapse-removed M5 models are not in Figure 25: their windows are read the same way, and the 22
# Figure-25 models are still checked against the 6-mouse Figure-25 table (session_nll below).
_LAPSE = (('m5_joint_dynamic_wslsHist_action_hist_no_short_lapse', core.NO_SHORT_LAPSE,
           'sensory_(actionHistory_wslsHistory_learnRatio_learnDynamicBlockSwitch)_noShortLapse'),
          ('m5_joint_dynamic_wslsHist_action_hist_no_long_lapse', core.NO_LONG_LAPSE,
           'sensory_(actionHistory_wslsHistory_learnRatio_learnDynamicBlockSwitch)_noLongLapse'))
_AFTER = 'm5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1'


def _insert(models, new):
    i = [m if isinstance(m, str) else m[0] for m in models].index(_AFTER) + 1
    return (*models[:i], *new, *models[i:])


REFERENCE = 'fig25_6mice_24models_mean_test_nll.csv'     # written to 06_audit/ (22 Figure-25 rows + the two new)
REGISTRY = model_nll.Registry(_insert(BASE.models, _LAPSE), BASE.mice, BASE.windows, DEFAULT_OUT/'06_audit'/REFERENCE,
                              _insert(BASE.selected, tuple(m for m, _, _ in _LAPSE)))
assert len(REGISTRY.all) == 24 and len(set(REGISTRY.all)) == 24 and set(REGISTRY.selected) <= set(REGISTRY.all)


def session_nll():
    """model_nll.session_nll for the 24 models: the 22 Figure-25 models (checked against the 6-mouse Figure-25
    table) plus the two lapse-removed models, all required to score the same trials in every session."""
    base = model_nll.session_nll(registry=BASE)
    rows = []
    for model, directory, label in _LAPSE:
        for mouse in BASE.mice:
            folders = [p for p in sorted((model_nll.RESULTS/directory/mouse/model_nll.WORKFLOW).glob('window_*')) if p.is_dir()]
            if len(folders) != BASE.windows[mouse]:
                raise ValueError(f'{directory}/{mouse}: {len(folders)} windows, expected {BASE.windows[mouse]}')
            rows += [dict(subject=mouse, model_id=model, label=label, **model_nll._window_row(f)) for f in folders]
    table = pd.concat([base, pd.DataFrame(rows)], ignore_index=True)
    counts = table.pivot_table(index=['subject', 'window_id'], columns='model_id', values='n_trials')
    if counts.shape[1] != 24 or counts.isna().any().any() or counts.nunique(axis=1).ne(1).any():
        raise ValueError('The 24 models are not scored on the same trials in every session')
    excluded = pd.Series(list(zip(table.subject, table.window_id))).isin(list(data.EXCLUDED)).to_numpy()
    return table.loc[~excluded].reset_index(drop=True)   # the clustered sessions only (data.EXCLUDED removed)


def reference_table(table):
    """The Figure-25-style mean table (per mouse and pooled equal-session) of the 24 models, over the clustered
    sessions (data.EXCLUDED removed, so MC17 and pooled values differ from Figure 25 for every model)."""
    per = table.pivot_table(index='model_id', columns='subject', values='nll', aggfunc='mean')[list(BASE.mice)]
    out = pd.DataFrame(dict(model_label=pd.Series(REGISTRY.label), pooled_equal_session=table.groupby('model_id').nll.mean()))
    return out.join(per).loc[list(REGISTRY.all)].rename_axis('model_id').reset_index()


def aligned(raw, out):
    """Per-session NLL of the 24 models, checked against the reference table saved by this run."""
    table = session_nll()
    saved = pd.read_csv(out/'06_audit'/REFERENCE)
    now = reference_table(table)
    pd.testing.assert_frame_equal(saved, now, check_exact=False, rtol=0, atol=1e-12)
    return model_nll.aligned(raw, table=table, registry=REGISTRY)
MARKERS = {m: pages.ALL_MOUSE_MARKERS[m] for m in data.COUNTS}
NOTE = ('Gain-input models: the full joint model (first column), the joint model without sensory, action history, WSLS '
        'history or dynamic context, and the full model without internal bias (kappa = 1), without the short lapse or '
        'without the long lapse; gain = L(model without it) - L(full).')


def build(out=DEFAULT_OUT):
    inputs = out/'01_clustering_input'
    raw = pd.read_csv(inputs/'window_metrics_parameters.csv')
    signed = pd.read_csv(inputs/'signed_feature_values.csv')
    runs._same_rows(raw, signed)
    gains = signed[list(core.FEATURES)].to_numpy()
    geom = core.normalize(gains)
    np.testing.assert_allclose(geom.z, np.load(inputs/'clustering_matrix.npy'), atol=1e-12)
    labels = runs._labels_by_k(out/'selected_session_clusters.csv', raw, core.REPORT_K)
    for k, lab in labels.items():
        np.testing.assert_array_equal(lab, core.full_labels(geom, k))
    labels = runs._median_order(labels, gains[:, 0])     # C1 = highest median signed sensory gain (as version3)

    losses = raw[[f'nll__{m}' for m in core.MODELS]].to_numpy()
    np.testing.assert_allclose(gains, losses[:, 1:]-losses[:, [0]], atol=1e-12, rtol=0)
    nll_all = aligned(raw, out)
    ids = [REGISTRY.by_directory[m] for m in core.MODELS]
    np.testing.assert_allclose(nll_all[ids].to_numpy(), losses, atol=1e-12, rtol=0,
                               err_msg='Gain-input NLLs differ from the Figure-25 per-session NLLs')
    observed = pd.read_csv(out/'05_cluster_tables/observed_session_metrics.csv')

    z = geom.z
    profiles = [('Raw: held-out NLL', 'NLL of the joint model without it (nats/trial)', losses[:, 1:], (runs.LN2, 'chance')),
                ('Signed gain', 'Gain g = L(without it) - L(full) (nats/trial)', gains, (0., '')),
                ('Normalized: unit-L2 direction', 'z = g+ / ||g+||_2 (unitless)', z, None)]
    common = dict(names=list(core.LABELS), ticks=list(core.TICKS), markers=MARKERS)
    page3 = dict(scatter=(gains, 'Signed gain (nats/trial)', 0.), title='Predictive gains across {k} clusters',
                 subtitle='Each point is one held-out session; dark bars show cluster medians.',
                 caption='Negative gain indicates worse held-out prediction. Signed gains are shown before clamping and normalization. '
                         'K-means uses positive gains with direct row L2 normalization (no column SD scaling).'
                         '\nProfiles: x = the mechanism removed from the full joint model (internal bias: kappa fixed to 1; lapses: set to 0); '
                         'one session, one vote.',
                 profiles=profiles, **common)
    page4 = dict(panels=[dict(title='Signed predictive gain, g', **pages.symmetric(gains, 'Signed gain (nats/trial)')),
                         dict(title='Normalized gain profile, z',
                              **pages.sequential(z, 'Unit-L2 direction (unitless)', lo=0., hi=1.)),
                         pages.m5_weights_panel(pages.m5_weights(raw))],
                 title='{k} clusters of predictive gain profiles',
                 subtitle='{n} held-out sessions  |  Seven model contrasts  |  Unit-L2 K-means clustering',
                 caption='One row per session; identical row order across panels. White lines separate clusters.\n'
                         'Within each cluster, rows follow the sensory-to-action angle theta. ' + pages.WEIGHT_CAPTION,
                 **common)
    return runs.Run(key='l2_7feat_6mice', method='Unit-L2 K-means (seven gains, six mice)', raw=raw[runs.IDS].copy(),
                    labels=labels, trials=runs._trials(out/'06_audit/reaction_time_trials.csv'), observed=observed,
                    report_dirs=lambda k: [out/f'04_clusters_K{k}'], tables_dir=out/'05_cluster_tables',
                    page1=lambda ll, k: plots.fingerprint(raw, gains, geom, ll, observed, k), page2=methods.page,
                    page3=page3, page4=page4,
                    order=lambda lab, k: pages.heatmap_order_default(geom.theta, geom.eligible, lab),
                    run_panel=('Held-out NLL:\ngain-input models', losses, [REGISTRY.label[i] for i in ids], NOTE),
                    nll20=nll_all, ks=core.REPORT_K, features=tuple(core.LABELS), cohort='the six M5 mice',
                    registry=REGISTRY,
                    extra_pages=(('11_strategy', strategy_distribution_page),))
