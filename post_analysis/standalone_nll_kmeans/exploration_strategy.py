"""Exploration: K5 strategy sequences per subject and pooled trajectory.

Rebuilt from the published unit-L2 figures and tables (the original script is not
in the repository). PDF plus PNG, like the originals.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

from . import data, plots

BINS = 5
INK, MUTED = '#222222', '#46515b'


def text_color(c):
    return INK if c == 5 else 'white'


def legend(fig, t, K, y, x, note_y, size):
    med = t.groupby('cluster').theta_deg.median()
    single = [c for c, n in t.groupby('cluster').size().items() if n == 1]
    ordered = [c for c in range(1, K + 1) if c not in single]
    text = 'Cluster (pooled median theta): ' + ('sensory-favoured → action-history-favoured' if med.reindex(ordered).is_monotonic_increasing
        else 'numbered by mean sensory share; theta is not monotonic across clusters')
    if single:
        text += f' (C{ordered[0]}–C{ordered[-1]}); ' + ', '.join(
            f'C{c} = 1 session, best-fitting model: {t.loc[t.cluster.eq(c), "dominant"].iloc[0]}' for c in single)
    fig.text(x, note_y, text, fontsize=size, color=MUTED, va='center')
    fig.legend(handles=[Patch(color=plots.COLORS[c - 1], label=f'C{c} ({med[c]:.0f}°)') for c in range(1, K + 1)],
               loc='center', bbox_to_anchor=(.53, y), ncol=K, frameon=False, fontsize=size + 1,
               handlelength=1.3, columnspacing=2.2)


def sequences_figure(t, K):
    fig, ax = plt.subplots(figsize=(13, 4.8))
    fig.subplots_adjust(left=.145, right=.965, top=.80, bottom=.40)
    fig.text(.04, .905, 'Strategy sequences across subjects', fontsize=21, weight='bold')
    fig.text(.04, .865, 'Five pooled clusters | one cell per held-out session | chronological order within each subject',
             fontsize=11, color=MUTED, va='center')
    mice = list(data.COUNTS)
    for y, mouse in enumerate(mice):
        g = t[t.subject.eq(mouse)].sort_values('window_id')
        for x, c in enumerate(g.cluster, 1):
            ax.add_patch(Rectangle((x - .5, y - .33), 1, .66, facecolor=plots.COLORS[c - 1], edgecolor='white', lw=1))
            ax.text(x, y, str(c), ha='center', va='center', fontsize=8.5, weight='bold', color=text_color(c))
        ax.text(len(g) + .8, y, f'n = {len(g)}', va='center', fontsize=10, color=MUTED)
    ax.set_xlim(.5, max(data.COUNTS.values()) + 3.1)
    ax.set_ylim(len(mice) - .4, -.6)
    ax.set_yticks(range(len(mice)), mice, fontsize=12)
    ax.tick_params(axis='y', length=0, pad=10)
    ax.set_xticks([1, *range(5, max(data.COUNTS.values()) + 1, 5)])
    ax.tick_params(axis='x', labelsize=11)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#aab0b5')
    ax.set_xlabel('Held-out session order', fontsize=11, labelpad=8)
    legend(fig, t, K, .175, .145, .235, 10.5)
    fig.text(.04, .065, 'Theta = atan2(action share, sensory share): 45° = equal fit; below 45° the sensory model fits better, above it the action-history model.\n'
             'Blank space after a row ends = no further observed sessions. Cluster labels are descriptive; medians are not cutoffs.',
             fontsize=9, color=MUTED, va='center', linespacing=1.6)
    return fig


def trajectory_figure(means, t, K):
    fig, ax = plt.subplots(figsize=(10.5, 6))
    fig.subplots_adjust(left=.105, right=.965, top=.77, bottom=.36)
    fig.text(.055, .91, 'Pooled strategy trajectory', fontsize=21, weight='bold')
    fig.text(.055, .885, 'K = 5 | average cluster proportions across 4 subjects | each subject contributes equally',
             fontsize=11, color=MUTED, va='center')
    base = np.zeros(BINS)
    for c in range(1, K + 1):
        v = means[means.cluster.eq(c)].sort_values('progress_bin').mean_subject_percent.to_numpy()
        ax.bar(range(BINS), v, .65, bottom=base, color=plots.COLORS[c - 1], edgecolor='white', lw=1)
        for x in range(BINS):
            if v[x] >= 5:
                ax.text(x, base[x] + v[x] / 2, f'{v[x]:.0f}%', ha='center', va='center', fontsize=10,
                        weight='bold', color=text_color(c))
        base += v
    for x, n in t.groupby('progress_bin').size().items():
        ax.text(x, 102.5, f'{n} sessions', ha='center', fontsize=9, color=MUTED)
    ax.set_xticks(range(BINS), [f'{20 * b}–{20 * b + 20}%' for b in range(BINS)], fontsize=11)
    ax.set_yticks(range(0, 101, 25), [f'{v}%' for v in range(0, 101, 25)], fontsize=11)
    ax.set_ylim(0, 110)
    ax.set_xlim(-.8, BINS - .2)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#aab0b5')
    ax.set_ylabel('Mean within-subject session proportion', fontsize=11)
    ax.set_xlabel('Progress through each subject’s observed sessions', fontsize=11, labelpad=8)
    legend(fig, t, K, .17, .105, .222, 9.5)
    fig.text(.055, .065, 'Within each progress bin: calculate cluster fractions separately for each subject, then average the four fractions.\n'
             'Relative progress aligns observation periods, not learning stages. Descriptive summary; no interpolation or smoothing.',
             fontsize=9, color=MUTED, va='center', linespacing=1.6)
    return fig


def tables(t, K):
    """Bin fractions per subject, then the equal-subject mean."""
    rows = []
    for (mouse, b), g in t.groupby(['subject', 'progress_bin']):
        for c in range(1, K + 1):
            n = int(g.cluster.eq(c).sum())
            rows.append(dict(subject=mouse, progress_bin=b, progress_start_percent=20 * b, progress_end_percent=20 * b + 20,
                             cluster=c, n_sessions=len(g), n_cluster_sessions=n, fraction=n / len(g)))
    fractions = pd.DataFrame(rows)
    means = fractions.groupby(['progress_bin', 'cluster']).agg(
        mean_subject_fraction=('fraction', 'mean'), n_subjects=('subject', 'nunique')).reset_index()
    means['mean_subject_percent'] = 100 * means.mean_subject_fraction
    return fractions, means


def align(t):
    t = t.sort_values(['subject', 'window_id']).reset_index(drop=True)
    g = t.groupby('subject')
    t['relative_progress'] = g.cumcount() / (g.session_id.transform('size') - 1)
    t['progress_bin'] = np.minimum((t.relative_progress * BINS).astype(int), BINS - 1)
    return t


def run(root, K=5):
    out = root / 'exploration'
    out.mkdir(parents=True, exist_ok=True)
    angle = pd.read_csv(root / '09_strategy_angle/strategy_angle_by_session.csv')
    # q = exp(-NLL): the largest q is the best-fitting standalone model in that session.
    gains = pd.read_csv(root / '01_clustering_input/likelihood_feature_values.csv')
    cols = list(gains.columns[-4:])
    t = align(angle)
    names = dict(zip(cols, plots.LABELS))
    t = t.merge(gains.assign(dominant=gains[cols].idxmax(axis=1).map(names))[['subject', 'session_id', 'dominant']],
                on=['subject', 'session_id'], validate='one_to_one')
    t['cluster'] = t[f'cluster_K{K}']
    fractions, means = tables(t, K)
    t[[*data.IDS, f'cluster_K{K}', 'theta_deg', 'off_plane_share']].to_csv(out / f'K{K}_strategy_sequences_across_subjects_data.csv', index=False)
    t[[*angle.columns, 'relative_progress', 'progress_bin']].to_csv(out / f'K{K}_strategy_trajectory_pooled_session_alignment.csv', index=False)
    fractions.to_csv(out / f'K{K}_strategy_trajectory_pooled_subject_bin_fractions.csv', index=False)
    means.to_csv(out / f'K{K}_strategy_trajectory_pooled_equal_subjects_data.csv', index=False)
    for name, fig in [('sequences_across_subjects', sequences_figure(t, K)),
                      ('trajectory_pooled_equal_subjects', trajectory_figure(means, t, K))]:
        for ext in ('pdf', 'png'):
            fig.savefig(out / f'K{K}_strategy_{name}.{ext}', facecolor='white', dpi=220)
        plt.close(fig)
