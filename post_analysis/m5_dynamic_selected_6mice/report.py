"""Run adapter: one selection variant (groups 1 = D, 2 = A0, 3 = I) rendered as an 11-page K3 report.

Inputs (sessions, gains, NLLs, trials, observed behaviour, M5 weights) are the saved, audited inputs of the
five-feature six-mouse clustering run. Group wording (D / A0 / I) and the key band come from the version3
helpers (m5_dynamic_selected.relabel / finalize) through the renderer's 'dynamic' hooks.
"""
import numpy as np
import pandas as pd

from post_analysis.cluster_report_pages import model_nll, pages, runs
from post_analysis.cluster_report_pages.strategy_distribution_page import strategy_distribution_page
from post_analysis.m5_dynamic_selected import naming, relabel
from post_analysis.m5_dynamic_selected import selection as v3
from post_analysis.m5_unit_l2_kmeans_five_features_6mice import core, plots
from post_analysis.m5_unit_l2_kmeans_five_features_6mice import report as five
from . import methods

NAME = 'dynamic_context_selected_sessions_m5_6mice'
DEFAULT_OUT = runs.CLUSTERING / NAME
SOURCE = five.DEFAULT_OUT
NOTE = five.NOTE


def build(vid, out=DEFAULT_OUT, source=SOURCE):
    inputs = source/'01_clustering_input'
    raw = pd.read_csv(inputs/'window_metrics_parameters.csv')
    signed = pd.read_csv(inputs/'signed_feature_values.csv')
    runs._same_rows(raw, signed)
    gains = signed[list(core.FEATURES)].to_numpy()
    geom = core.normalize(gains)
    table = pd.read_csv(out/'00_selection/session_selection_table.csv')
    runs._same_rows(raw, table)
    labels = {3: table[f'group_{vid}'].astype(int).to_numpy()}
    losses = raw[[f'nll__{m}' for m in core.MODELS]].to_numpy()
    np.testing.assert_allclose(gains, losses[:, 1:]-losses[:, [0]], atol=1e-12, rtol=0)
    np.testing.assert_allclose(table.test_dynamic_gain, gains[:, core.FEATURES.index('dynamic_context_total')], atol=0, rtol=0)
    nll_all = model_nll.aligned(raw, registry=five.REGISTRY)
    observed = pd.read_csv(source/'05_cluster_tables/observed_session_metrics.csv')
    positive = geom.positive
    counts = {g: int((labels[3] == g).sum()) for g in (1, 2, 3)}
    common = dict(names=list(core.LABELS), ticks=list(core.TICKS), markers=five.MARKERS)
    profiles = [('Raw: held-out NLL', 'NLL of the joint model without it (nats/trial)', losses[:, 1:], (runs.LN2, 'chance')),
                ('Signed gain', 'Gain g = L(without it) - L(full) (nats/trial)', gains, (0., '')),
                ('Positive gain (not normalized)', 'g+ = max(g, 0) (nats/trial)', positive, None)]
    page3 = dict(scatter=(gains, 'Signed gain (nats/trial)', 0.), title='Predictive gains across {k} clusters',
                 subtitle='Each point is one held-out session; dark bars show cluster medians.',
                 caption='Negative gain indicates worse held-out prediction. Signed gains are shown before clamping. '
                         f'Groups come from the {vid} selection rule, not from clustering these gains.'
                         '\nProfiles: x = the mechanism removed from the full joint model (internal bias: kappa fixed to 1); '
                         'one session, one vote.',
                 profiles=profiles, **common)
    page4 = dict(panels=[dict(title='Signed predictive gain, g', **pages.symmetric(gains, 'Signed gain (nats/trial)')),
                         dict(title='Positive gain, g+', **pages.sequential(positive, 'Positive gain, max(g, 0) (nats/trial)',
                                                                             lo=0., hi=float(positive.max()))),
                         pages.m5_weights_panel(pages.m5_weights(raw))],
                 title='{k} clusters of predictive gain profiles',
                 subtitle='{n} held-out sessions  |  Five model contrasts  |  ' + f'dynamic-context selection {vid}',
                 caption='One row per session; identical row order across panels. White lines separate clusters.\n'
                         'Within each cluster, rows follow the sensory-to-action angle theta. ' + pages.WEIGHT_CAPTION,
                 **common)
    folder = out/naming.FOLDERS[vid]
    ids = [five.REGISTRY.by_directory[m] for m in core.MODELS]
    return runs.Run(key='dynamic', method=f'{vid} selection', raw=raw[runs.IDS].copy(), labels=labels,
                    trials=runs._trials(source/'06_audit/reaction_time_trials.csv'), observed=observed,
                    report_dirs=lambda k: [folder/'04_groups'], tables_dir=folder/'05_group_tables',
                    page1=lambda ll, k: plots.fingerprint(raw, gains, geom, ll, observed, k),
                    page2=methods.page(vid, v3.DESCRIPTION[vid], counts), page3=page3, page4=page4,
                    order=lambda lab, k: pages.heatmap_order_default(geom.theta, geom.eligible, lab),
                    run_panel=('Held-out NLL:\ngain-input models', losses, [five.REGISTRY.label[i] for i in ids], NOTE),
                    nll20=nll_all, ks=(3,), context=lambda: relabel.groups(vid), folder_name=lambda k: '04_groups',
                    features=tuple(core.LABELS), cohort='the six M5 mice', registry=five.REGISTRY,
                    extra_pages=(('11_strategy', strategy_distribution_page),))
