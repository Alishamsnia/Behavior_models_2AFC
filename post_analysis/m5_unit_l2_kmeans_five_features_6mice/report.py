"""Run adapter for the shared 10-page K-report renderer (post_analysis.cluster_report_pages.render).

Built from the saved inputs of this run (like cluster_report_pages.runs.m5_run for version3), so a
K-report can be re-rendered without reloading the fits. Same pages, layout and wording as the
version3 unit-L2 reports, with five gain columns, six mice and the 6-mouse / 22-model Figure-25 set
on page 4 (its selected panel adds internalBias_lapse and the full M5 model without internal bias).
"""
import numpy as np
import pandas as pd

from post_analysis.cluster_report_pages import model_nll, pages, runs
from post_analysis.cluster_report_pages.strategy_distribution_page import strategy_distribution_page
from . import core, data, methods, plots

NAME = 'sliding_window_pattern_exploration_zero_anchored_rowl2_kmeans_five_features_m5_6mice'
DEFAULT_OUT = runs.CLUSTERING / NAME
REGISTRY = model_nll.SIX_MICE
MARKERS = {m: pages.ALL_MOUSE_MARKERS[m] for m in data.COUNTS}
NOTE = ('Gain-input models: the full joint model (first column), the joint model without sensory, action history, WSLS '
        'history or dynamic context, and the full model without internal bias (kappa = 1); gain = L(model without it) - L(full).')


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
    nll_all = model_nll.aligned(raw, registry=REGISTRY)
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
                         '\nProfiles: x = the mechanism removed from the full joint model (internal bias: kappa fixed to 1); '
                         'one session, one vote.',
                 profiles=profiles, **common)
    page4 = dict(panels=[dict(title='Signed predictive gain, g', **pages.symmetric(gains, 'Signed gain (nats/trial)')),
                         dict(title='Normalized gain profile, z',
                              **pages.sequential(z, 'Unit-L2 direction (unitless)', lo=0., hi=1.)),
                         pages.m5_weights_panel(pages.m5_weights(raw))],
                 title='{k} clusters of predictive gain profiles',
                 subtitle='{n} held-out sessions  |  Five model contrasts  |  Unit-L2 K-means clustering',
                 caption='One row per session; identical row order across panels. White lines separate clusters.\n'
                         'Within each cluster, rows follow the sensory-to-action angle theta. ' + pages.WEIGHT_CAPTION,
                 **common)
    return runs.Run(key='l2_5feat_6mice', method='Unit-L2 K-means (five gains, six mice)', raw=raw[runs.IDS].copy(),
                    labels=labels, trials=runs._trials(out/'06_audit/reaction_time_trials.csv'), observed=observed,
                    report_dirs=lambda k: [out/f'04_clusters_K{k}'], tables_dir=out/'05_cluster_tables',
                    page1=lambda ll, k: plots.fingerprint(raw, gains, geom, ll, observed, k), page2=methods.page,
                    page3=page3, page4=page4,
                    order=lambda lab, k: pages.heatmap_order_default(geom.theta, geom.eligible, lab),
                    run_panel=('Held-out NLL:\ngain-input models', losses, [REGISTRY.label[i] for i in ids], NOTE),
                    nll20=nll_all, ks=core.REPORT_K, features=tuple(core.LABELS), cohort='the six M5 mice',
                    registry=REGISTRY,
                    extra_pages=(('11_strategy', strategy_distribution_page),))
