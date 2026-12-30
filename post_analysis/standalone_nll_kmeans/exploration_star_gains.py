"""Exploration: four-feature *star* signed gains, grouped by the standalone-NLL share clusters.

No re-clustering. Sessions and labels come from the standalone-NLL share K-means run
(selected_session_clusters.csv, chosen K). Gain values come from the star
variant's signed (pre-clamp, pre-normalisation) table:
    sensory  = L(const) - L(S)
    action   = L(S) - L(S+AH)
    wsls     = L(S) - L(S+WH)
    dynamic  = L(S) - L(S+Bdynamic)
Page 1 reproduces the layout of the M5 report's page 3 with these values.
Page 2 places the M5 unique-contribution gains (L(drop) - L(A), read from the
published M5 Ward run's signed table) next to the star gains for every feature and cluster.
The output file name keeps the M5-run name for figure parity.

Run:  python -B -m post_analysis.standalone_nll_kmeans.exploration_star_gains [--K 5]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from . import plots
from .exploration_hazard import CLUSTER_DIR

STAR_DIR = CLUSTER_DIR.parent / 'sliding_window_pattern_exploration_zero_anchored_colstd_rowl2_ward_four_features_star'
# This run's own feature table holds standalone NLLs, so M5 gains come from the published M5 Ward run.
M5_DIR = CLUSTER_DIR.parent / 'Version2_ward is the best' / 'sliding_window_pattern_exploration_zero_anchored_colstd_rowl2_ward_four_features_m5'
FEATURES = ['sensory', 'action_history_total', 'wsls_history_total', 'dynamic_context_total']
STAR_FORMULAS = ['L(const) − L(S)', 'L(S) − L(S+AH)', 'L(S) − L(S+WH)', 'L(S) − L(S+Bdynamic)']
M5_FORMULAS = ['L(F) − L(A)', 'L(D) − L(A)', 'L(C) − L(A)', 'L(B) − L(A)']
INK, MUTED = '#1f303c', '#52616b'


def load(root, K: int) -> pd.DataFrame:
    labels = pd.read_csv(root / 'selected_session_clusters.csv')
    labels = labels[(labels.K == K) & (labels.cluster_label > 0)][['subject', 'session_id', 'cluster_label']]
    star = pd.read_csv(STAR_DIR / '01_clustering_input/signed_feature_values.csv')
    m5 = pd.read_csv(M5_DIR / '01_clustering_input/signed_feature_values.csv')
    t = labels.merge(star[['subject', 'session_id'] + FEATURES], on=['subject', 'session_id'],
                     how='left', validate='1:1')
    t = t.merge(m5[['subject', 'session_id'] + FEATURES], on=['subject', 'session_id'], how='left',
                validate='1:1', suffixes=('_star', '_m5'))
    missing = t[[f'{f}_{x}' for f in FEATURES for x in ('star', 'm5')]].isna().any(axis=1)
    if missing.any():
        raise ValueError(f'{int(missing.sum())} sessions have no star gains: '
                         f'{t.loc[missing, "session_id"].tolist()[:5]}')
    return t.reset_index(drop=True)


def star_page(t: pd.DataFrame, k: int):
    fig, axes = plt.subplots(2, 2, figsize=(15, 15))
    fig.subplots_adjust(left=.10, right=.96, bottom=.12, top=.85, hspace=.38, wspace=.30)
    rng = np.random.default_rng(11)
    for j, ax in enumerate(axes.flat):
        g = t[f'{FEATURES[j]}_star'].to_numpy()
        for c in range(1, k + 1):
            for mouse, marker in plots.MOUSE_MARKERS.items():
                ix = np.flatnonzero(t.cluster_label.eq(c) & t.subject.eq(mouse))
                ax.scatter(c + rng.uniform(-.15, .15, len(ix)), g[ix], marker=marker,
                           color=plots.COLORS[c - 1], s=38, edgecolors='white', linewidths=.4)
            ax.plot([c - .23, c + .23], [np.median(g[t.cluster_label.eq(c)])] * 2, color='#263238', lw=2.5)
        ax.axhline(0, color='#8a969e', ls=':', lw=1)
        ax.set_xticks(range(1, k + 1), [f'C{c}' for c in range(1, k + 1)])
        ax.set_title(plots.LABELS[j], loc='left', fontsize=17, pad=26, weight='bold')
        ax.text(0, 1.035, STAR_FORMULAS[j], transform=ax.transAxes, fontsize=11, color=MUTED)
        ax.set_ylabel('Signed gain (nats/trial)', fontsize=13)
        ax.tick_params(labelsize=12)
        ax.set_box_aspect(1)
    handles = [plt.Line2D([], [], marker=m, ls='', color=MUTED, label=s, ms=8)
               for s, m in plots.MOUSE_MARKERS.items()]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.96, .925),
               ncol=len(plots.MOUSE_MARKERS), frameon=False, fontsize=12)
    fig.text(.10, .965, f'Star predictive gains across {k} standalone-NLL share clusters', fontsize=25, weight='bold', color=INK)
    fig.text(.10, .925, 'Each point is one held-out session; dark bars show cluster medians. '
             'Clusters = standalone-NLL share K-means labels (not re-clustered).', fontsize=13, color=MUTED)
    fig.text(.10, .045, 'Gains from the four-feature star contrasts: each history term added alone to the '
             'sensory model S (not removed from the joint model).\nSigned gains before clamping and '
             'normalization; negative gain = worse held-out prediction.', fontsize=11, color=MUTED)
    return fig


def comparison_page(t: pd.DataFrame, k: int):
    fig, axes = plt.subplots(2, 2, figsize=(15, 15))
    fig.subplots_adjust(left=.10, right=.96, bottom=.12, top=.85, hspace=.38, wspace=.30)
    rng = np.random.default_rng(12)
    off = .2
    for j, ax in enumerate(axes.flat):
        f = FEATURES[j]
        for c in range(1, k + 1):
            sel = t.cluster_label.eq(c).to_numpy()
            col = plots.COLORS[c - 1]
            m5, st = t.loc[sel, f'{f}_m5'].to_numpy(), t.loc[sel, f'{f}_star'].to_numpy()
            jit = rng.uniform(-.07, .07, sel.sum())
            ax.scatter(c - off + jit, m5, s=22, facecolor='white', edgecolor=col, linewidths=1)
            ax.scatter(c + off + jit, st, s=22, color=col, edgecolors='white', linewidths=.4)
            for x, v in ((c - off, np.median(m5)), (c + off, np.median(st))):
                ax.plot([x - .12, x + .12], [v] * 2, color='#263238', lw=2.3)
        ax.axhline(0, color='#8a969e', ls=':', lw=1)
        ax.set_xticks(range(1, k + 1), [f'C{c}' for c in range(1, k + 1)])
        ax.set_title(plots.LABELS[j], loc='left', fontsize=17, pad=26, weight='bold')
        ax.text(0, 1.035, f'M5 (hollow, left): {M5_FORMULAS[j]}    star (filled, right): {STAR_FORMULAS[j]}',
                transform=ax.transAxes, fontsize=10, color=MUTED)
        ax.set_ylabel('Signed gain (nats/trial)', fontsize=13)
        ax.tick_params(labelsize=12)
        ax.set_box_aspect(1)
    handles = [plt.Line2D([], [], marker='o', ls='', mfc='white', mec=MUTED, ms=8, label='M5 unique contribution'),
               plt.Line2D([], [], marker='o', ls='', color=MUTED, ms=8, label='Star (added to S alone)')]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.96, .925), ncol=2, frameon=False, fontsize=12)
    fig.text(.10, .965, f'M5 vs star gains across {k} standalone-NLL share clusters', fontsize=25, weight='bold', color=INK)
    fig.text(.10, .925, 'Same sessions; dark bars show cluster medians for each method.',
             fontsize=13, color=MUTED)
    fig.text(.10, .045, 'M5: loss when the term is dropped from the full joint model A (unique contribution, '
             'competes with the other histories).\nStar: gain when the term is added alone to the sensory '
             'model S. Signed gains before clamping and normalization.', fontsize=11, color=MUTED)
    return fig


def run(root, K=5):
    t = load(root, K)
    out_dir = root / 'exploration'
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f'K{K}_star_signed_gains_by_m5_cluster'
    with PdfPages(out_dir / f'{stem}.pdf') as pdf:
        for fig in (star_page(t, K), comparison_page(t, K)):
            pdf.savefig(fig, facecolor='white')
            plt.close(fig)
    t.to_csv(out_dir / f'{stem}.csv', index=False)
    med = t.groupby('cluster_label')[[f'{f}_{s}' for f in FEATURES for s in ('m5', 'star')]].median()
    print(med.round(4).T.to_string())
    print('wrote', out_dir / f'{stem}.pdf')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--K', type=int, default=5)
    run(CLUSTER_DIR, p.parse_args().K)
