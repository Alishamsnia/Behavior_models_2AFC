"""Render the full cluster figure set for one selection variant (groups D / A0 / I as K=3).

Reuses post_analysis.m5_raw_kmeans unchanged. Group labels replace cluster labels;
nothing is re-clustered. Folder names are renamed after rendering.
"""
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pypdf import PdfReader, PdfWriter
from threadpoolctl import threadpool_limits

from post_analysis.zero_anchored_ward import behavior
from post_analysis.m5_raw_kmeans import (core, data, plots, pipeline as raw_pipeline, k3_figures, sequences, followup,
                                         block_age, block_age_single_page, exploration_hazard, exploration_alpha,
                                         exploration_star_gains, exploration_strategy)
from post_analysis.m5_raw_kmeans.illustrator_reports import save as vector_save
from post_analysis.m5_raw_kmeans.poster_k5 import gains_page, heatmap_page
from . import relabel, selection

K = 3
RENAME = {'04_clusters_K3': '04_groups', '10_all_clusters_block_age_and_sequences_K3': '10_block_age_and_sequences',
          '05_cluster_tables': '05_group_tables', '07_hypothesis_followup': '07_hypothesis_followup'}


def methods_page(vid, table):
    def page(k):
        fig = plt.figure(figsize=(16, 11))
        fig.suptitle(f'{vid}: dynamic-context session selection (no clustering)', x=.055, y=.965, ha='left', fontsize=19, weight='bold')
        n = {g: int(table[f'group_{vid}'].eq(g).sum()) for g in selection.GROUPS}
        blocks = [
            ('1  Unique dynamic-context gain',
             'g_dyn = NLL(M5 without dynamic context) - NLL(full M5), mean over shared trials (nats/trial).\n'
             'g_sens = NLL(M5 without sensory) - NLL(full M5). Ratio = g_dyn / max(g_sens, 0.001).'),
            ('2  Selection rule for this variant',
             f'{vid}: {selection.DESCRIPTION[vid]}; always requires an active dynamic component (weight_dynamic > 0.001).\n'
             + 'Selected using the held-out TEST session of this window; the same test session is plotted.'),
            ('3  Groups in every figure',
             f'D = selected (n = {n[1]}).  A0 = active dynamic component, not selected (n = {n[2]}).  '
             f'I = inactive dynamic component (n = {n[3]}).\nThe same held-out test sessions and trials as the clustering runs; '
             'no clustering is performed here.'),
            ('4  Interpretation',
             'B - A removes the whole dynamic-context component, so D sessions show predictive value of context tracking, '
             'not block-age hazard specifically.\nSee 00_selection for the block-age-specific M2 static - dynamic annotation, '
             'bootstrap intervals and convergence. Behavior is descriptive; sessions and events are dependent.'),
        ]
        y = .86
        for head, body in blocks:
            fig.text(.07, y, head, fontsize=14, weight='bold'); fig.text(.08, y - .035, body, fontsize=11, va='top', linespacing=1.6)
            y -= .2
        return fig
    return page


def strategy_table(raw, geom, labels):
    return raw[data.IDS].assign(sensory_positive=geom.positive[:, 0], action_positive=geom.positive[:, 1],
                                theta_rad=geom.theta, theta_deg=np.degrees(geom.theta), angle_valid=np.isfinite(geom.theta),
                                off_plane_share=geom.off_plane_share, largest_positive_gain=geom.norm, eligible=geom.eligible,
                                cluster_K3=labels.cluster_label.to_numpy())


def poster_report(root, raw, gains, geom, ll, observed, trials_csv, page_methods):
    """K3 report in the poster layout (as illustrator_reports.refresh, without the K-means label check)."""
    trials = pd.read_csv(trials_csv)
    for col in ['model_evaluated', 'negative_lick', 'latency_eligible', 'choice_eligible', 'is_rare']:
        trials[col] = data.binary_flags(trials[col])
    dest = root / '04_clusters_K3'
    tables = root / '05_cluster_tables'
    tagged = behavior.attach(trials, ll); trans, rare = behavior.event_tables(tagged)
    summary = pd.read_csv(tables / 'K3_rt_condition_summary.csv'); tests = pd.read_csv(tables / 'K3_rt_pairwise_tests.csv')
    duration = pd.read_csv(tables / 'K3_rt_duration_binned_extended.csv'); bin_tests = pd.read_csv(tables / 'K3_rt_binwise_pairwise_tests.csv')
    records = []

    def choice():
        fig, rec = k3_figures.choice_page(tagged, trans, rare); records.append(rec); return fig
    figures = [('1_fingerprint', lambda: plots.fingerprint(raw, gains, geom, ll, observed, K)[0]),
               ('2_methods', lambda: page_methods(K)),
               ('3_gains_raw_units', lambda: gains_page(raw, gains, ll, K)),
               ('4_session_heatmap', lambda: heatmap_page(raw, gains, geom, ll, K)),
               ('5_choice_behavior', choice),
               ('6_reaction_time', lambda: k3_figures.duration_page(duration, bin_tests)),
               ('7_reaction_time_mean_sem', lambda: k3_figures.mean_page(summary, tests)),
               ('8_reaction_time_transitions', lambda: k3_figures.transition_page(trans)[0])]
    writer, last = PdfWriter(), PdfWriter()
    for i, (name, make) in enumerate(figures, 1):
        fig = make()
        if i in (6, 7): fig.set_size_inches(26, 26)
        vector_save(fig, dest / f'K3_{name}')
        page = PdfReader(dest / f'K3_{name}.pdf').pages[0]
        writer.add_page(page)
        if i >= 5: last.add_page(page)
    with (dest / 'K3_report.pdf').open('wb') as f: writer.write(f)
    with (dest / 'K3_updated_pages_5_to_8.pdf').open('wb') as f: last.write(f)
    records[0].to_csv(tables / 'K3_choice_behavior_plotted.csv', index=False)
    fig = k3_figures.mean_page(summary, tests, error='sd'); fig.set_size_inches(26, 26)
    vector_save(fig, dest / 'K3_7_reaction_time_mean_sd')
    shutil.copy2(dest / 'K3_4_session_heatmap.pdf', dest / 'K3_4_session_heatmap_illustrator.pdf')


def run(vid, out, shared, trials, observed, block_bootstrap=1000, scan_bootstrap=2000):
    """trials: in-memory trials from data.raw_behavior (as in the clustering pipeline)."""
    root = out / vid
    for folder in ('01_clustering_input', '05_cluster_tables', '09_strategy_angle'):
        (root / folder).mkdir(parents=True)
    raw = pd.read_csv(shared / 'window_metrics_parameters.csv')
    signed = pd.read_csv(shared / 'signed_feature_values.csv')
    pd.testing.assert_frame_equal(raw[data.IDS], signed[data.IDS])
    gains = signed[list(core.FEATURES)].to_numpy(); geom = core.normalize(gains)
    table = pd.read_csv(shared / 'session_selection_table.csv')
    pd.testing.assert_frame_equal(table[data.IDS], raw[data.IDS])
    labels = raw[data.IDS].assign(variant=vid, K=K, cluster_label=table[f'group_{vid}'].astype(int))
    if set(labels.cluster_label) != {1, 2, 3}:
        raise ValueError(f'{vid}: every group must be non-empty')
    for name in ('window_metrics_parameters', 'signed_feature_values', 'positive_feature_values'):
        shutil.copy2(shared / f'{name}.csv', root / '01_clustering_input' / f'{name}.csv')
    labels.to_csv(root / 'selected_session_clusters.csv', index=False)
    strategy_table(raw, geom, labels).to_csv(root / '09_strategy_angle/strategy_angle_by_session.csv', index=False)
    page_methods = methods_page(vid, table)
    ll = labels.reset_index(drop=True)
    print(f'[{vid}] groups', ll.cluster_label.value_counts().sort_index().to_dict(), flush=True)
    original_methods = plots.methods
    plots.methods = page_methods
    exploration_hazard.FOCUS = 1      # full-range hazard row for D
    try:
        with threadpool_limits(limits=1), relabel.groups(vid):
            raw_pipeline.report(raw, gains, geom, labels, trials, observed, root)
            poster_report(root, raw, gains, geom, ll, observed, shared / 'reaction_time_trials.csv', page_methods)
            tagged = behavior.attach(trials, ll)
            sequences.run(tagged, ll, root / '04_clusters_K3/sequence_performance')
            followup.run(tagged, ll, root / '07_hypothesis_followup')
            block_trials = pd.read_csv(shared / 'reaction_time_trials.csv', float_precision='round_trip')
            block_age.run(block_trials, ll, root, block_bootstrap, scan_bootstrap, K)
            block_age_single_page.make(root / '10_all_clusters_block_age_and_sequences_K3', K)
            for module in (exploration_hazard, exploration_alpha, exploration_star_gains):
                module.run(root, K=K)
            relabel.DIGIT_CELLS = True       # sequence cells print the bare group number
            try:
                exploration_strategy.run(root, K=K)
            finally:
                relabel.DIGIT_CELLS = False
    finally:
        plots.methods = original_methods
    for old, new in RENAME.items():
        if old != new:
            (root / old).rename(root / new)
    print(f'[{vid}] done', flush=True)
    return root
