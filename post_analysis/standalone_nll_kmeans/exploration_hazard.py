"""Exploration: fitted switch hazard h_B(r) for the sessions of one K-means cluster.

For each session in the chosen cluster, take the parameters of the window whose
held-out test session it is, and draw
    h_B(r) = sigmoid(ah + bh * (min(r, 65) - 23)),  r = 1..80
for two models:
  * M2_dynamic_block_length_v1 (sensory + dynamic block prior, no history),
  * M5_joint_dynamic_wslsHist_action_hist (full joint model A of this clustering);
    only its dynamic-prior parameters (ah, bh) are used.
The bold line is the mean of the per-session curves at each r (+/- SEM band).

Run:  python -B -m post_analysis.standalone_nll_kmeans.exploration_hazard [--K 5]
"""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CLUSTER_DIR = (ROOT / 'results_post_analysis/expanded_model_comparison/pooled/clustering/'
               'sliding_window_pattern_exploration_standalone_nll_l1share_kmeans_four_models')
SLIDING = ROOT / 'results_sliding_window'
M2_ID = 'M2_dynamic_block_length_v1'
M2_NAMES = ("w", "s0", "ell_short", "ell_long", "kappa", "ah", "delta0", "bh")
M5_ID = 'M5_joint_dynamic_wslsHist_action_hist'
CENTER, R_MAX = 23, 65
R = np.arange(1, 81)
MOUSE_COLORS = {'MC06': '#4477AA', 'MC07': '#EE6677', 'MC08': '#228833', 'YH24LG': '#AA3377'}
MODEL_COLORS = {'M2': '#222222', 'M5': '#EE7733'}
# Same cluster colours as the K-means report figures (plots.COLORS, C1 first).
CLUSTER_COLORS = ['#4477AA', '#EE6677', '#228833', '#AA3377', '#CCBB44', '#66CCEE', '#EE7733', '#777777']

plt.rcParams.update({'pdf.fonttype': 42, 'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False})


def hazard(ah, bh):
    x = ah + bh * (np.minimum(R, R_MAX) - CENTER)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def _winner_params(window_dir: Path):
    fit = json.loads((window_dir / 'fit_result.json').read_text())
    runs = [r for r in fit['runs'] if r.get('start_id') == fit.get('winner_start_id')]
    if len(runs) != 1:
        raise ValueError(f'no unique winner in {window_dir}')
    return dict(zip(M2_NAMES, runs[0]['best_constrained_parameters'])), bool(runs[0].get('converged'))


@lru_cache(maxsize=None)
def m2_params_by_test_session(subject: str) -> dict:
    out = {}
    for d in sorted((SLIDING / M2_ID / subject / 'full_session_matched_v1').glob('window_*')):
        man = d / 'window_manifest.json'
        if not man.exists() or not (d / 'fit_result.json').exists():
            continue
        m = json.loads(man.read_text())
        params, converged = _winner_params(d)
        out[m['test_session_id']] = dict(params, window_id=m['window_id'], converged=converged)
    return out


def collect(root, K: int, cluster: int) -> pd.DataFrame:
    labels = pd.read_csv(root / 'selected_session_clusters.csv')
    sel = labels[(labels.K == K) & (labels.cluster_label == cluster)]
    wm = pd.read_csv(root / '01_clustering_input/window_metrics_parameters.csv')
    sel = sel.merge(wm, on=['subject', 'window_id', 'session_id', 'test_rank'], how='left', validate='1:1')
    m2_cache, rows = {}, []
    for _, s in sel.iterrows():
        if s.subject not in m2_cache:
            m2_cache[s.subject] = m2_params_by_test_session(s.subject)
        m2 = m2_cache[s.subject].get(s.session_id)
        if m2 is None:
            raise ValueError(f'no M2 window with test session {s.session_id}')
        rows.append({
            'subject': s.subject, 'session_id': s.session_id, 'cluster_window_id': int(s.window_id),
            'm2_window_id': m2['window_id'], 'm2_converged': m2['converged'],
            'm2_ah': m2['ah'], 'm2_bh': m2['bh'], 'm2_delta0': m2['delta0'],
            'm5_ah': s[f'param__{M5_ID}__ah'], 'm5_bh': s[f'param__{M5_ID}__bh'],
            'm5_delta0': s[f'param__{M5_ID}__delta0'],
            'm5_weight_dynamic': s[f'param__{M5_ID}__weight_dynamic'],
            'm5_converged': s[f'converged__{M5_ID}'],
            'dynamic_context_total': s['m5_gain__dynamic_context_total'],  # M5 unique dynamic gain
        })
    return pd.DataFrame(rows)


def _panel(ax, table, prefix, title, color, xmax=80, legend=True):
    curves = np.vstack([hazard(a, b) for a, b in zip(table[f'{prefix}_ah'], table[f'{prefix}_bh'])])
    off = (table.m5_weight_dynamic <= 0).to_numpy() if prefix == 'm5' else np.zeros(len(table), bool)
    for (_, row), c, o in zip(table.iterrows(), curves, off):
        if o:  # dynamic weight fitted to 0: ah/bh never moved from their (M2-derived) start
            ax.plot(R, c, color='.55', lw=.9, ls=(0, (3, 2)), alpha=.8)
        else:
            ax.plot(R, c, color=MOUSE_COLORS.get(row.subject, '.5'), lw=.9, alpha=.55)
    if off.any():
        sub = curves[~off]
        ax.plot(R, sub.mean(0), color=color, lw=1.6, ls='--',
                label=f'mean of {len(sub)} sessions with weight_dynamic > 0')
        ax.plot([], [], color='.55', lw=.9, ls=(0, (3, 2)),
                label=f'{off.sum()} sessions with weight_dynamic = 0\n(prior unused; ah/bh = start values)')
        if legend:
            ax.legend(fontsize=8, frameon=False, loc='upper left')
    mean = curves.mean(0)
    sem = curves.std(0, ddof=1) / np.sqrt(len(curves)) if len(curves) > 1 else np.zeros(len(R))
    ax.fill_between(R, mean - sem, mean + sem, color=color, alpha=.25, lw=0)
    ax.plot(R, mean, color=color, lw=2.8)
    ax.axvline(CENTER, color='.6', ls=':', lw=.8)
    ax.axvline(R_MAX, color='.6', ls='--', lw=.8)
    ax.set_title(title, loc='left', fontsize=11)
    ax.set_xlabel('Run length r (trials since block start)')
    ax.set_ylabel('Switch hazard h_B(r)')
    _xaxis(ax, xmax)
    return mean, sem


def _xaxis(ax, xmax):
    ax.set_xlim(1, xmax)
    if xmax <= 30:
        ax.axvspan(10, 16, color='#CCBB44', alpha=.18, lw=0)
        ax.set_xticks([1, 5, 10, 16, 20, 25, 30])


def _curves(table, prefix):
    return np.vstack([hazard(a, b) for a, b in zip(table[f'{prefix}_ah'], table[f'{prefix}_bh'])])


def _means_panel(ax, table, xmax, title, legend):
    out = {}
    for key, prefix, lab in (('M2', 'm2', 'sensory_dynamic (M2)'), ('M5', 'm5', 'M5 joint — dynamic part')):
        c = _curves(table, prefix)
        mean = c.mean(0)
        sem = c.std(0, ddof=1) / np.sqrt(len(c)) if len(c) > 1 else np.zeros(len(R))
        ax.fill_between(R, mean - sem, mean + sem, color=MODEL_COLORS[key], alpha=.25, lw=0)
        ax.plot(R, mean, color=MODEL_COLORS[key], lw=2.8, label=lab)
        out[key] = mean
    ax.axvline(CENTER, color='.6', ls=':', lw=.8)
    ax.axvline(R_MAX, color='.6', ls='--', lw=.8)
    ax.set_title(title, loc='left', fontsize=11)
    ax.set_xlabel('Run length r (trials since block start)')
    _xaxis(ax, xmax)
    if legend:
        ax.legend(fontsize=9, frameon=False, loc='upper left')
    return out


def _cluster_row(axes, table, cluster, xmax, top):
    n_off = int((table.m5_weight_dynamic <= 0).sum())
    tag = f'C{cluster} (n={len(table)})' + ('' if xmax > 30 else ', r ≤ 30')
    _panel(axes[0], table, 'm2', f'{tag} — M2 sensory_dynamic', MODEL_COLORS['M2'], xmax)
    _panel(axes[1], table, 'm5', f'{tag} — M5 dynamic prior ({n_off} w_dyn=0)',
           MODEL_COLORS['M5'], xmax, legend=top)
    _means_panel(axes[2], table, xmax, f'{tag} — means', legend=top)
    axes[0].text(-.2, .5, f'Cluster {cluster}', transform=axes[0].transAxes, rotation=90,
                 va='center', ha='center', fontsize=13, weight='bold', color=CLUSTER_COLORS[cluster - 1])


def make_pdf(tables: dict, K: int, focus: int, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    clusters = sorted(tables)
    nrows = 2 + len(clusters)
    with PdfPages(out) as pdf:
        fig, grid = plt.subplots(nrows, 3, figsize=(17, 4.6 * nrows + 1.6), sharey=True)
        fig.subplots_adjust(left=.07, right=.98, top=1 - 1.5 / (4.6 * nrows + 1.6),
                            bottom=.9 / (4.6 * nrows + 1.6), wspace=.12, hspace=.42)
        allt = pd.concat(tables.values(), ignore_index=True)
        fig.suptitle(f'Fitted block-switch hazard h_B(r) by cluster — K{K} '
                     f'({len(allt)} sessions)', x=.05, y=.995, ha='left', fontsize=16, weight='bold')
        fig.text(.05, 1 - .75 / (4.6 * nrows + 1.6),
                 'h_B(r) = sigmoid(ah + bh·(min(r,65) − 23)). One thin line per session (parameters of the window '
                 'whose test session it is), coloured by mouse; bold = mean of curves ± SEM; grey dashed = M5 '
                 'sessions with weight_dynamic = 0 (prior unused).\n'
                 f'Row 1: cluster {focus}, full range.  Rows 2–{nrows - 1}: each cluster, r = 1–30.  '
                 'Last row: cluster means overlaid.  Yellow band = trials 10–16; dotted r = 23 (center); '
                 'dashed r = 65 (cap).', fontsize=9, color='.3', va='top')
        _cluster_row(grid[0], tables[focus], focus, 80, top=True)
        handles = [plt.Line2D([], [], color=c, lw=1.5) for c in MOUSE_COLORS.values()]
        counts = tables[focus].subject.value_counts()
        grid[0, 0].legend(handles, [f'{m} (n={counts.get(m, 0)})' for m in MOUSE_COLORS],
                          fontsize=8, frameon=False, loc='upper left', title='Mouse', title_fontsize=8)
        for row, c in enumerate(clusters, start=1):
            _cluster_row(grid[row], tables[c], c, 30, top=False)
        # Last row: per-cluster means overlaid, then the all-session average.
        last = grid[-1]
        for col, (prefix, name) in enumerate((('m2', 'sensory_dynamic (M2)'), ('m5', 'M5 joint — dynamic prior'))):
            ax = last[col]
            for c in clusters:
                ax.plot(R, _curves(tables[c], prefix).mean(0), color=CLUSTER_COLORS[c - 1], lw=2.4,
                        label=f'C{c} (n={len(tables[c])})')
            ax.plot(R, _curves(allt, prefix).mean(0), color='black', lw=1.6, ls='--',
                    label=f'all sessions (n={len(allt)})')
            ax.axvline(CENTER, color='.6', ls=':', lw=.8)
            ax.set_title(f'Cluster means — {name}, r ≤ 30', loc='left', fontsize=11)
            ax.set_xlabel('Run length r (trials since block start)')
            ax.set_ylabel('Mean switch hazard h_B(r)')
            _xaxis(ax, 30)
            ax.legend(fontsize=8, frameon=False, loc='upper left')
        _means_panel(last[2], allt, 30, f'All {len(allt)} sessions — means compared, r ≤ 30', legend=True)
        last[0].text(-.2, .5, 'Average', transform=last[0].transAxes, rotation=90,
                     va='center', ha='center', fontsize=13, weight='bold')
        pdf.savefig(fig, facecolor='white')
        plt.close(fig)
        # Page 2: M2 cluster means only, y zoomed, shading trials 10-25.
        fig, ax = plt.subplots(figsize=(9, 6.2))
        fig.subplots_adjust(left=.11, right=.97, top=.86, bottom=.12)
        fig.suptitle(f'Cluster means — sensory_dynamic (M2) h_B(r), K{K}, r ≤ 30', x=.11, y=.965, ha='left',
                     fontsize=14, weight='bold')
        fig.text(.11, .905, 'Mean of per-session h_B(r) curves; y-axis zoomed. Shaded band = trials 10–25; '
                 'dotted r = 23 (center).', fontsize=9, color='.3')
        ax.axvspan(10, 25, color='#CCBB44', alpha=.18, lw=0)
        top = 0.0
        for c in clusters:
            m = _curves(tables[c], 'm2').mean(0)
            ax.plot(R, m, color=CLUSTER_COLORS[c - 1], lw=2.6, label=f'C{c} (n={len(tables[c])})')
            top = max(top, m[R <= 30].max())
        m = _curves(allt, 'm2').mean(0)
        ax.plot(R, m, color='black', lw=1.8, ls='--', label=f'all sessions (n={len(allt)})')
        ax.axvline(CENTER, color='.6', ls=':', lw=.8)
        ax.set_xlim(1, 30)
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
        ax.set_ylim(0, top * 1.08)
        ax.set_xlabel('Run length r (trials since block start)')
        ax.set_ylabel('Mean switch hazard h_B(r)')
        ax.legend(fontsize=9, frameon=False, loc='upper left')
        pdf.savefig(fig, facecolor='white')
        plt.close(fig)


FOCUS = 3  # cluster shown at full range in row 1


def run(root, K=5):
    labels = pd.read_csv(root / 'selected_session_clusters.csv')
    clusters = sorted(int(c) for c in labels.loc[labels.K == K, 'cluster_label'].unique() if c > 0)
    tables = {c: collect(root, K, c) for c in clusters}
    out_dir = root / 'exploration'
    stem = f'K{K}_hazard_hB_M2_vs_M5_by_cluster'
    make_pdf(tables, K, FOCUS, out_dir / f'{stem}.pdf')
    combined = pd.concat([t.assign(cluster=c) for c, t in tables.items()], ignore_index=True)
    combined.to_csv(out_dir / f'{stem}_parameters.csv', index=False)
    print(combined.groupby('cluster').size())
    print('wrote', out_dir / f'{stem}.pdf')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--K', type=int, default=5)
    run(CLUSTER_DIR, p.parse_args().K)
