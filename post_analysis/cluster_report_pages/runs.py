"""One adapter per clustering run: its own inputs, label order, row order, wording and gain-input models.

Every adapter returns a Run whose sessions are the 128 held-out test sessions in the run's own
saved row order; every table it uses is checked against that order before use. Clusters are
numbered by descending MEDIAN sensory value of the run, the value drawn as the dark bar on page 3
(C1 = most sensory: highest median signed sensory gain; for the standalone run, lowest median sensory
NLL). The numbering is recomputed here from the saved partitions (_median_order); the partitions
themselves are unchanged. Dynamic-context groups (D / A0 / I) keep their rule-defined order.
"""
from contextlib import nullcontext
from dataclasses import dataclass, field
import importlib
from typing import Callable

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list

from . import methods_math, model_nll, pages

CLUSTERING = model_nll.REPO/'results_post_analysis/expanded_model_comparison/pooled/clustering'
IDS = ['subject', 'window_id', 'test_rank', 'session_id']
FLAGS = ['model_evaluated', 'negative_lick', 'latency_eligible', 'choice_eligible', 'is_rare']
LN2 = float(np.log(2))
M5_ORDER = ('M5_joint_dynamic_wslsHist_action_hist', 'M5_pure_joint_dynamic_wslsHist_action_hist',
            'M5_joint_dynamic_wslsHist', 'M5_joint_dynamic_action_hist', 'M5_joint_wslsHist_action_hist')
M5_ID = {d: model_nll.BY_DIRECTORY[d] for d in M5_ORDER}
M5_NOTE = ('Gain-input models: the full joint model (first column) and the joint model without sensory, action history, '
           'WSLS history or dynamic context; gain = L(model without it) - L(full).')


@dataclass
class Run:
    key: str
    method: str
    raw: pd.DataFrame                       # IDS in the run's saved row order
    labels: dict                            # K -> int array (display numbering), aligned with raw
    trials: pd.DataFrame
    observed: pd.DataFrame
    report_dirs: Callable                   # K -> list of folders that receive the K-report
    tables_dir: object                      # folder for the report tables
    page1: Callable                         # (ll, k) -> figure
    page2: Callable                         # k -> figure
    page3: dict
    page4: dict
    order: Callable                         # (lab, k) -> row order
    run_panel: tuple                        # (title, matrix, column labels, note)
    nll20: pd.DataFrame
    ks: tuple = (2, 3, 4, 5)
    context: Callable = nullcontext
    folder_name: Callable = field(default=lambda k: f'04_clusters_K{k}')
    features: tuple = tuple(pages.FEATURE_NAMES)   # page 3/9 feature names, in matrix column order
    cohort: str = 'the four M5 mice'               # page 5 caption
    registry: model_nll.Registry = model_nll.DEFAULT   # page 4 Figure-25 model set (nll20 columns)
    extra_pages: tuple = ()                        # (page_name, maker(run, k) -> (fig, {table: frame})) after page 10

    def frame(self, k):
        return self.raw[IDS].assign(K=k, cluster_label=self.labels[k])


def _trials(path):
    from post_analysis.zero_anchored_ward.data import binary_flags
    trials = pd.read_csv(path)
    for col in FLAGS:
        trials[col] = binary_flags(trials[col])
    return trials


def _same_rows(reference, *frames):
    for frame in frames:
        pd.testing.assert_frame_equal(reference[IDS].reset_index(drop=True).astype({'session_id': str}),
                                      frame[IDS].reset_index(drop=True).astype({'session_id': str}), check_dtype=False)


def _median_order(labels, sensory):
    """Renumber each K so C1 has the highest median sensory value (ties: the saved label)."""
    out = {}
    for k, lab in labels.items():
        ranked = sorted((-np.median(sensory[lab == c]), c) for c in range(1, k+1))
        mapping = {0: 0} | {c: rank for rank, (_, c) in enumerate(ranked, 1)}   # 0 = unresolved, kept
        out[k] = np.array([mapping[c] for c in lab], int)
        medians = [np.median(sensory[out[k] == c]) for c in range(1, k+1)]
        assert all(a >= b for a, b in zip(medians, medians[1:])), medians
    return out


def _labels_by_k(path, raw, ks):
    table = pd.read_csv(path)
    out = {}
    for k in ks:
        ll = table[table.K.eq(k)].reset_index(drop=True)
        _same_rows(raw, ll)
        out[k] = ll.cluster_label.to_numpy(int)
    return out


def _m5_profiles(losses, gains, z, z_title, z_label):
    return [('Raw: held-out NLL', 'NLL of the joint model without it (nats/trial)', losses[:, 1:], (LN2, 'chance')),
            ('Signed gain', 'Gain g = L(without it) - L(full) (nats/trial)', gains, (0., '')),
            (z_title, z_label, z, None)]


def m5_run(key):
    spec = dict(
        l2=('m5_unit_l2_kmeans', 'Unit-L2 K-means', 'sliding_window_pattern_exploration_zero_anchored_rowl2_kmeans_four_features_m5',
            'Normalized: unit-L2 direction', 'z = g+ / ||g+||_2 (unitless)', 'Normalized gain profile, z', 'Unit-L2 direction (unitless)',
            'Unit-L2 K-means clustering', 'K-means uses positive gains with direct row L2 normalization (no column SD scaling).'),
        linf=('m5_linf_kmeans', 'L-inf K-means', 'sliding_window_pattern_exploration_zero_anchored_rowlinf_kmeans_four_features_m5',
              'Normalized: fraction of largest gain', 'z = g+ / max(g+) (unitless)', 'Normalized gain profile, z',
              'Fraction of largest gain (unitless)', 'L-inf K-means clustering',
              'K-means uses positive gains with direct row L-inf normalization (no column SD scaling).'),
        raw=('m5_raw_kmeans', 'Unnormalized K-means', 'sliding_window_pattern_exploration_zero_anchored_raw_kmeans_four_features_m5',
             'Clustering input: positive gain (not normalized)', 'g+ = max(g, 0) (nats/trial)', 'Positive gain (K-means input), g+',
             'Positive gain, max(g, 0) (nats/trial)', 'K-means clustering, no normalization',
             'K-means uses positive gains without any normalization.'),
    )[key]
    package, method, folder, z_title, z_label, z_panel, z_cbar, cluster_text, k_caption = spec
    core = importlib.import_module(f'post_analysis.{package}.core')
    plots = importlib.import_module(f'post_analysis.{package}.plots')
    out = CLUSTERING/folder
    inputs = out / ('01_input_tables' if (out/'01_input_tables').exists() else '01_clustering_input')
    raw = pd.read_csv(inputs/'window_metrics_parameters.csv')
    signed = pd.read_csv(inputs/'signed_feature_values.csv')
    _same_rows(raw, signed)
    gains = signed[list(core.FEATURES)].to_numpy()
    geom = core.normalize(gains)
    np.testing.assert_allclose(geom.z, np.load(out/'01_clustering_input/clustering_matrix.npy'), atol=1e-12)
    labels = _labels_by_k(out/'selected_session_clusters.csv', raw, (2, 3, 4, 5))
    for k, lab in labels.items():
        np.testing.assert_array_equal(lab, core.full_labels(geom, k))
    labels = _median_order(labels, gains[:, 0])
    return _m5_like(key, method, raw, gains, geom, labels, plots, out, z_title, z_label, z_panel, z_cbar,
                    cluster_text, k_caption, page2=dict(l2=methods_math.m5_l2, linf=methods_math.m5_linf, raw=methods_math.m5_raw)[key],
                    report_dirs=lambda k: [out/f'04_clusters_K{k}'], tables_dir=out/'05_cluster_tables',
                    trials=_trials(out/'06_audit/reaction_time_trials.csv'),
                    observed=pd.read_csv(out/'05_cluster_tables/observed_session_metrics.csv'))


def _m5_like(key, method, raw, gains, geom, labels, plots, out, z_title, z_label, z_panel, z_cbar, cluster_text, k_caption,
             page2, report_dirs, tables_dir, trials, observed, ks=(2, 3, 4, 5), context=nullcontext, folder_name=None):
    nll20 = model_nll.aligned(raw)
    losses = raw[[f'nll__{m}' for m in M5_ORDER]].to_numpy()
    np.testing.assert_allclose(nll20[[M5_ID[m] for m in M5_ORDER]].to_numpy(), losses, atol=1e-12, rtol=0)
    np.testing.assert_allclose(gains, losses[:, 1:]-losses[:, [0]], atol=1e-12, rtol=0)
    z = geom.z
    z_spec = (pages.sequential(z, z_cbar, lo=0., hi=1.) if key != 'raw' and key != 'dynamic'
              else pages.sequential(z, z_cbar, lo=0., hi=float(z.max())))
    page3 = dict(scatter=(gains, 'Signed gain (nats/trial)', 0.), title='Predictive gains across {k} clusters',
                 subtitle='Each point is one held-out session; dark bars show cluster medians.',
                 caption='Negative gain indicates worse held-out prediction. Signed gains are shown before clamping and normalization. '
                         + k_caption + '\nProfiles: x = the mechanism removed from the full joint model; one session, one vote.',
                 profiles=_m5_profiles(losses, gains, z, z_title, z_label))
    page4 = dict(panels=[dict(title='Signed predictive gain, g', **pages.symmetric(gains, 'Signed gain (nats/trial)')),
                         dict(title=z_panel, **z_spec)],
                 title='{k} clusters of predictive gain profiles',
                 subtitle='{n} held-out sessions  |  Four model contrasts  |  ' + cluster_text,
                 caption='One row per session; identical row order across panels. White lines separate clusters.\n'
                         'Within each cluster, rows follow the sensory-to-action angle theta.')
    run = Run(key=key, method=method, raw=raw[IDS].copy(), labels=labels, trials=trials, observed=observed,
              report_dirs=report_dirs, tables_dir=tables_dir,
              page1=lambda ll, k: plots.fingerprint(raw, gains, geom, ll, observed, k)[0], page2=page2,
              page3=page3, page4=page4,
              order=lambda lab, k: pages.heatmap_order_default(geom.theta, geom.eligible, lab),
              run_panel=('Held-out NLL:\ngain-input models', losses, [model_nll.LABEL[M5_ID[m]] for m in M5_ORDER], M5_NOTE),
              nll20=nll20, ks=ks, context=context)
    if folder_name:
        run.folder_name = folder_name
    return run


def standalone_run():
    core = importlib.import_module('post_analysis.standalone_nll_kmeans.core')
    plots = importlib.import_module('post_analysis.standalone_nll_kmeans.plots')
    out = CLUSTERING/'sliding_window_pattern_exploration_standalone_nll_l1share_kmeans_four_models'
    raw = pd.read_csv(out/'01_clustering_input/window_metrics_parameters.csv')
    table = pd.read_csv(out/'01_clustering_input/nll_feature_values.csv')
    _same_rows(raw, table)
    nll = table[list(core.FEATURES)].to_numpy()
    geom = core.normalize(nll)
    np.testing.assert_allclose(geom.z, np.load(out/'01_clustering_input/clustering_matrix.npy'), atol=1e-12)
    labels = _labels_by_k(out/'selected_session_clusters.csv', raw, (2, 3, 4, 5))
    for k, lab in labels.items():
        np.testing.assert_array_equal(lab, core.full_labels(geom, k))
    labels = _median_order(labels, -nll[:, 0])   # lower median sensory NLL = more sensory
    nll20 = model_nll.aligned(raw)
    ids = [model_nll.BY_DIRECTORY[d] for d in core.STANDALONE]
    np.testing.assert_allclose(nll20[ids].to_numpy(), nll, atol=1e-12, rtol=0)
    observed = pd.read_csv(out/'05_cluster_tables/observed_session_metrics.csv')
    q = np.exp(-nll)
    page3 = dict(scatter=(nll, 'Held-out NLL (nats/trial)', LN2), title='Standalone-model NLL across {k} clusters',
                 subtitle='Each point is one held-out session; dark bars show cluster medians; dotted line = ln 2 (chance).',
                 caption='Lower NLL = better held-out prediction. K-means uses the per-session shares w = exp(-L) / sum exp(-L).\n'
                         'Profiles: x = the standalone model (sensory, action history, WSLS history or dynamic context alone); '
                         'one session, one vote.',
                 profiles=[('Raw: held-out NLL', 'Held-out NLL of the standalone model (nats/trial)', nll, (LN2, 'chance')),
                           ('Per-trial likelihood', 'q = exp(-L): geometric-mean P(observed choice)', q, (.5, 'chance')),
                           ('Normalized: share (clustering input)', 'w = q / sum(q) (unitless; row sums to 1)', geom.z, (.25, 'equal'))])
    page4 = dict(panels=[dict(title='Held-out NLL, L', **pages.sequential(nll, 'Mean NLL L (nats/trial); lower = better', 'viridis_r')),
                         dict(title='Share of exp(-NLL) (K-means input), w', **pages.sequential(geom.z, 'Share w = exp(-L) / sum exp(-L)'))],
                 title='{k} clusters of standalone-model fit profiles',
                 subtitle='{n} held-out sessions  |  Four standalone models  |  K-means on per-session exp(-NLL) shares',
                 caption='One row per session; identical row order across panels. White lines separate clusters.\n'
                         'Within each cluster, rows follow the sensory-to-action share angle theta. Each share row sums to 1.')
    return Run(key='standalone', method='Standalone-NLL share K-means', raw=raw[IDS].copy(), labels=labels,
               trials=_trials(out/'06_audit/reaction_time_trials.csv'), observed=observed,
               report_dirs=lambda k: [out/f'04_clusters_K{k}'], tables_dir=out/'05_cluster_tables',
               page1=lambda ll, k: plots.fingerprint(raw, nll, geom, ll, observed, k)[0], page2=methods_math.standalone,
               page3=page3, page4=page4, order=lambda lab, k: pages.heatmap_order_default(geom.theta, geom.eligible, lab),
               run_panel=('Held-out NLL:\ngain-input models', nll, [model_nll.LABEL[m] for m in ids],
                          'Gain-input models: the four standalone models whose NLLs are the clustering input (no gain is formed).'),
               nll20=nll20)


def star_run():
    from post_analysis.zero_anchored_ward import core, data, plots
    out = CLUSTERING/'sliding_window_pattern_exploration_zero_anchored_colstd_rowl2_ward_four_features_star'
    src = out/'01_clustering_input'
    raw = pd.read_csv(src/'window_metrics_parameters.csv', float_precision='round_trip')
    signed = pd.read_csv(src/'signed_feature_values.csv', float_precision='round_trip')
    rows = pd.read_csv(src/'session_normalization_audit.csv', float_precision='round_trip')
    positive = pd.read_csv(src/'positive_feature_values.csv', float_precision='round_trip')
    scaled = pd.read_csv(src/'column_scaled_feature_values.csv', float_precision='round_trip')
    _same_rows(raw, signed, rows, positive, scaled)
    features = list(core.FEATURES)
    gains = signed[features].to_numpy()
    scale = pd.read_csv(src/'feature_scaling.csv').set_index('feature').loc[features, 'denominator']
    geom = core.Geometry(positive=positive[features].to_numpy(), scale=scale.to_numpy(), scaled=scaled[features].to_numpy(),
                         norm=rows.pre_l2_norm.to_numpy(), z=np.load(src/'clustering_matrix.npy'),
                         eligible=data.binary_flags(rows.eligible).to_numpy())
    np.testing.assert_allclose(geom.z, core.normalize(gains).z, atol=1e-12)
    tree = np.load(src/'ward_linkage.npy')
    # Display numbering: descending median signed sensory gain, computed from the original Ward labels.
    original = _labels_by_k(out/'selected_session_clusters.csv', raw, (2, 3, 4, 5))
    display = pd.read_csv(out/'session_display_labels.csv')
    for k, lab in original.items():
        saved = display[display.K.eq(k)].reset_index(drop=True)
        _same_rows(raw, saved)
        np.testing.assert_array_equal(lab, saved.original_cluster_label.to_numpy())
    labels = _median_order(original, gains[:, 0])
    nll20 = model_nll.aligned(raw)
    models = ['m0_sensory', 'm1_action_kernel', 'm1_stimulus_kernel', 'm2_dynamic']
    for m in models:
        np.testing.assert_allclose(raw[f'test_nll__{m}'], nll20[m], atol=1e-12, rtol=0)
    losses = np.column_stack([raw.constant_test_nll.to_numpy(), nll20[models].to_numpy()])
    np.testing.assert_allclose(gains, np.column_stack([losses[:, 0]-losses[:, 1], losses[:, [1]]-losses[:, 2:]]), atol=1e-12, rtol=0)
    observed = pd.read_csv(out/'05_cluster_tables/observed_session_metrics.csv')
    leaf = np.flatnonzero(geom.eligible)[leaves_list(tree)]

    def order(lab, k):
        # Clusters contiguous (display number), Ward leaf order kept within each cluster.
        return np.array(sorted(leaf, key=lambda i: lab[i]), int)
    page3 = dict(scatter=(gains, 'Signed gain (nats/trial)', 0.), title='Predictive gains across {k} clusters',
                 subtitle='Each point is one held-out session; dark bars show cluster medians.',
                 caption='Gains: Sensory = L(const) - L(S); Action / WSLS history / Dynamic context = L(S) - L(S + that term). '
                         'Ward uses max(g, 0), global column-SD scaling and row L2.\nProfiles: x = the model that adds that term '
                         '(sensory model for Sensory); one session, one vote. C1 = highest median signed sensory gain.',
                 profiles=[('Raw: held-out NLL', 'NLL of the model with that term (nats/trial)', losses[:, 1:], (LN2, 'chance')),
                           ('Signed gain', 'Gain over the reference model (nats/trial)', gains, (0., '')),
                           ('Normalized: column-SD + row-L2', 'z = u / ||u||_2, u = g+ / SD(g+) (unitless)', geom.z, None)])
    page4 = dict(panels=[dict(title='Signed predictive gain, g', **pages.symmetric(gains, 'Signed gain (nats/trial)')),
                         dict(title='Normalized gain profile, z', **pages.sequential(geom.z, 'Column-SD + row-L2 direction (unitless)', lo=0., hi=1.))],
                 title='{k} clusters of gain-over-sensory profiles',
                 subtitle='{n} held-out sessions  |  Gains over sensory  |  Zero-anchored Ward clustering',
                 caption='One row per session; identical row order across panels. White lines separate clusters.\n'
                         'Clusters numbered by descending median signed sensory gain; within each cluster rows keep Ward leaf order.')
    return Run(key='star', method='Zero-anchored Ward', raw=raw[IDS].copy(), labels=labels,
               trials=_trials(out/'06_audit/reaction_time_trials.csv'), observed=observed,
               report_dirs=lambda k: [out/f'04_clusters_K{k}', out/f'reports_sensory_ordered/04_clusters_K{k}'],
               tables_dir=out/'reports_sensory_ordered/05_cluster_tables',
               page1=lambda ll, k: plots.fingerprint(raw, gains, geom, ll, observed, k, sensory_order=True)[0],
               page2=methods_math.star,
               page3=page3, page4=page4, order=order,
               run_panel=('Held-out NLL:\ngain-input models', losses,
                          ['constant choice (Bernoulli)'] + [model_nll.LABEL[m] for m in models],
                          'Gain-input models: constant choice and the sensory model (Sensory gain = L(const) - L(sensory_lapse)); '
                          'other gains = L(sensory_lapse) - L(sensory + that term).'),
               nll20=nll20)


DYNAMIC = CLUSTERING/'dynamic_context_selected_sessions_m5'
VARIANTS = ('A1', 'A2', 'A3', 'A4', 'R1', 'R2', 'R3', 'T')


def dynamic_run(vid):
    from post_analysis.m5_raw_kmeans import core, plots
    from post_analysis.m5_dynamic_selected import relabel, variant, naming
    raw_run = CLUSTERING/'sliding_window_pattern_exploration_zero_anchored_raw_kmeans_four_features_m5'
    out = naming.variant_path(DYNAMIC, vid)
    inputs = out / ('01_input_tables' if (out/'01_input_tables').exists() else '01_clustering_input')
    raw = pd.read_csv(inputs/'window_metrics_parameters.csv')
    signed = pd.read_csv(inputs/'signed_feature_values.csv')
    _same_rows(raw, signed)
    gains = signed[list(core.FEATURES)].to_numpy()
    geom = core.normalize(gains)
    table = pd.read_csv(DYNAMIC/'00_selection/session_selection_table.csv')
    _same_rows(raw, table)
    saved = pd.read_csv(out/('session_groups.csv' if (out/'session_groups.csv').exists() else 'selected_session_clusters.csv'))
    _same_rows(raw, saved)
    labels = {3: naming.group_codes(saved['cluster_label'] if 'cluster_label' in saved else saved['group']).to_numpy()}
    for v in VARIANTS:
        table[f'group_{v}'] = naming.group_codes(table[f'group_{v}'])
    np.testing.assert_array_equal(labels[3], table[f'group_{vid}'].to_numpy())
    # Same sessions, gains and trials as the raw-gain clustering run.
    published = pd.read_csv(raw_run/'01_clustering_input/signed_feature_values.csv')
    _same_rows(raw, published)
    np.testing.assert_allclose(gains, published[list(core.FEATURES)].to_numpy(), atol=0, rtol=0)
    from post_analysis.m5_dynamic_selected import selection
    counts = {g: int(table[f'group_{vid}'].eq(g).sum()) for g in (1, 2, 3)}
    methods = methods_math.dynamic(vid, selection.DESCRIPTION[vid], counts)
    return _m5_like('dynamic', f'{vid} selection', raw, gains, geom, labels, plots, out,
                    'Positive gain (not normalized)', 'g+ = max(g, 0) (nats/trial)', 'Positive gain, g+',
                    'Positive gain, max(g, 0) (nats/trial)', f'dynamic-context selection {vid}',
                    'Groups come from the selection rule, not from clustering these gains.',
                    page2=methods, report_dirs=lambda k: [out/'04_groups'], tables_dir=out/'05_group_tables',
                    trials=_trials(raw_run/'06_audit/reaction_time_trials.csv'),
                    observed=pd.read_csv(raw_run/'05_cluster_tables/observed_session_metrics.csv'),
                    ks=(3,), context=lambda: relabel.groups(vid), folder_name=lambda k: '04_groups')


def all_runs():
    yield 'l2', lambda: m5_run('l2')
    yield 'linf', lambda: m5_run('linf')
    yield 'raw', lambda: m5_run('raw')
    yield 'standalone', standalone_run
    yield 'star', star_run
    for vid in VARIANTS:
        yield f'dynamic_{vid}', (lambda v=vid: dynamic_run(v))
