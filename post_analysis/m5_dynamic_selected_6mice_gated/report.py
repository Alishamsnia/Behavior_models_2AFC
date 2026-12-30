"""Run adapter: one sensory-gated tier (0 = not sensory-guided, 1 = D, 2 = A0, 3 = I) as a 12-page K3 report.

Same inputs as m5_dynamic_selected_6mice.report (the five-feature six-mouse run), with two differences:
opto-stimulated trials are masked in the behaviour tables, and page 12 (equal-mouse sequence dynamics) is added.
"""
import numpy as np
import pandas as pd

from post_analysis.cluster_report_pages import model_nll, pages, runs
from post_analysis.cluster_report_pages.strategy_distribution_page import strategy_distribution_page
from post_analysis.m5_dynamic_selected import naming, relabel
from post_analysis.m5_unit_l2_kmeans_five_features_6mice import core, plots
from post_analysis.m5_unit_l2_kmeans_five_features_6mice import report as five
from . import methods, selection
from .equal_mouse_sequences import equal_mouse_page

NAME = 'dynamic_context_selected_sessions_m5_6mice_sensory_gated'
DEFAULT_OUT = runs.CLUSTERING / NAME
SOURCE = five.DEFAULT_OUT
NOTE = five.NOTE


def mask_opto(trials):
    """Opto-stimulated trials drop out of every behaviour measure; rows stay so sequence timelines have no gaps."""
    t = trials.copy()
    opto = pd.to_numeric(t.opto_tag, errors='coerce').fillna(0).gt(0).to_numpy()
    t.loc[opto, 'correct'] = np.nan
    t.loc[opto, ['choice_eligible', 'latency_eligible']] = False
    return t, int(opto.sum())


def order(theta, lab):
    theta = np.nan_to_num(theta, nan=np.pi)
    return np.array(sorted(np.flatnonzero(lab > 0), key=lambda i: (lab[i], theta[i], i)), int)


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
    np.testing.assert_allclose(table.test_sensory_gain, gains[:, core.FEATURES.index('sensory')], atol=0, rtol=0)
    nll_all = model_nll.aligned(raw, registry=five.REGISTRY)
    observed = pd.read_csv(source/'05_cluster_tables/observed_session_metrics.csv')
    trials, _ = mask_opto(runs._trials(source/'06_audit/reaction_time_trials.csv'))
    positive = geom.positive
    counts = {g: int((labels[3] == g).sum()) for g in (0, 1, 2, 3)}
    common = dict(names=list(core.LABELS), ticks=list(core.TICKS), markers=five.MARKERS)
    gate = f'Groups come from the sensory-gated {vid} rule, not from clustering these gains.'
    profiles = [('Raw: held-out NLL', 'NLL of the joint model without it (nats/trial)', losses[:, 1:], (runs.LN2, 'chance')),
                ('Signed gain', 'Gain g = L(without it) - L(full) (nats/trial)', gains, (0., '')),
                ('Positive gain (not normalized)', 'g+ = max(g, 0) (nats/trial)', positive, None)]
    page3 = dict(scatter=(gains, 'Signed gain (nats/trial)', 0.), title='Predictive gains across {k} clusters',
                 subtitle='Each point is one held-out session; dark bars show cluster medians.',
                 caption='Negative gain indicates worse held-out prediction. Signed gains are shown before clamping. ' + gate +
                         f'\nSessions with sensory gain < {selection.GATE:g} nats/trial are not sensory-guided and excluded. '
                         'Profiles: x = the mechanism removed from the full joint model (internal bias: kappa fixed to 1); one session, one vote.',
                 profiles=profiles, **common)
    page4 = dict(panels=[dict(title='Signed predictive gain, g', **pages.symmetric(gains, 'Signed gain (nats/trial)')),
                         dict(title='Positive gain, g+', **pages.sequential(positive, 'Positive gain, max(g, 0) (nats/trial)',
                                                                             lo=0., hi=float(positive.max()))),
                         pages.m5_weights_panel(pages.m5_weights(raw))],
                 title='{k} clusters of predictive gain profiles',
                 subtitle='{n} held-out sessions  |  Five model contrasts  |  ' + f'sensory-gated selection {vid}',
                 caption='One row per gated session (not sensory-guided sessions omitted); identical row order across panels. '
                         'White lines separate clusters.\nWithin each cluster, rows follow the sensory-to-action angle theta. '
                         + pages.WEIGHT_CAPTION, **common)
    folder = out/naming.FOLDERS[vid]
    ids = [five.REGISTRY.by_directory[m] for m in core.MODELS]
    return runs.Run(key='dynamic', method=f'{vid} selection', raw=raw[runs.IDS].copy(), labels=labels,
                    trials=trials, observed=observed,
                    report_dirs=lambda k: [folder/'04_groups'], tables_dir=folder/'05_group_tables',
                    page1=lambda ll, k: plots.fingerprint(raw, gains, geom, ll, observed, k),
                    page2=methods.page(vid, selection.DESCRIPTION[vid], counts), page3=page3, page4=page4,
                    order=lambda lab, k: order(geom.theta, lab),
                    run_panel=('Held-out NLL:\ngain-input models', losses, [five.REGISTRY.label[i] for i in ids], NOTE),
                    nll20=nll_all, ks=(3,), context=lambda: relabel.groups(vid), folder_name=lambda k: '04_groups',
                    features=tuple(core.LABELS), cohort='the six M5 mice', registry=five.REGISTRY,
                    extra_pages=(('11_strategy', strategy_distribution_page), ('12_equal_mouse_sequences', equal_mouse_page)))
