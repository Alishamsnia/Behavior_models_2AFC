"""Exploration: history learning rates (alpha) by K-means cluster.

For every clustered session, take the window whose held-out test session it is
and read the delta-rule learning rate alpha (rho <- rho + alpha*(U - rho)) of
  * M5_joint_dynamic_wslsHist_action_hist (full joint model): alpha_action, alpha_wsls
  * M1_action_kernel_v1   (sensory_actionHist):  alpha = sigmoid(a)
  * M1_stimulus_kernel_v1 (sensory_wslsHist):    alpha = sigmoid(a)
In M5 a history alpha is only identified when that history's mixture weight
is > 1e-6; sessions with weight ≈ 0 are drawn hollow and left out of the mean.

Run:  python -B -m post_analysis.standalone_nll_kmeans.exploration_alpha [--K 5]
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

from .exploration_hazard import CLUSTER_DIR, SLIDING, CLUSTER_COLORS

M5_ID = 'M5_joint_dynamic_wslsHist_action_hist'
M1 = {'action': ('M1_action_kernel_v1', 'sensory_actionHist'),
      'wsls': ('M1_stimulus_kernel_v1', 'sensory_wslsHist')}
M1_NAMES = ("w", "s0", "ell_short", "ell_long", "kappa", "a")
MODEL_COLORS = {'M5': '#EE7733', 'M1': '#222222'}
# M5 history weights below this are numerically zero (optimizer leaves ~1e-17); alpha unidentified.
WEIGHT_EPS = 1e-6

plt.rcParams.update({'pdf.fonttype': 42, 'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False})


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def _winner(window_dir: Path):
    for path in (window_dir / 'starts' / 'multistart_summary.json', window_dir / 'fit_result.json'):
        if path.exists():
            summary = json.loads(path.read_text())
            runs = [r for r in summary.get('runs', []) if r.get('start_id') == summary.get('winner_start_id')]
            if len(runs) == 1:
                return runs[0]
    raise ValueError(f'no unique winner in {window_dir}')


@lru_cache(maxsize=None)
def m1_alpha_by_test_session(model_id: str, subject: str) -> dict:
    out = {}
    for d in sorted((SLIDING / model_id / subject / 'full_session_matched_v1').glob('window_*')):
        man = d / 'window_manifest.json'
        if not man.exists():
            continue
        m = json.loads(man.read_text())
        run = _winner(d)
        params = dict(zip(M1_NAMES, run['best_constrained_parameters']))
        out[m['test_session_id']] = dict(alpha=float(_sigmoid(params['a'])), window_id=m['window_id'],
                                         converged=bool(run.get('converged')))
    return out


def collect(root, K: int) -> pd.DataFrame:
    labels = pd.read_csv(root / 'selected_session_clusters.csv')
    labels = labels[(labels.K == K) & (labels.cluster_label > 0)]
    wm = pd.read_csv(root / '01_clustering_input/window_metrics_parameters.csv')
    t = labels.merge(wm, on=['subject', 'window_id', 'session_id', 'test_rank'], how='left', validate='1:1')
    p = f'param__{M5_ID}__'
    rows = []
    for _, s in t.iterrows():
        row = {'subject': s.subject, 'session_id': s.session_id, 'window_id': int(s.window_id),
               'cluster': int(s.cluster_label), 'm5_converged': s[f'converged__{M5_ID}']}
        for h in ('action', 'wsls'):
            row[f'm5_alpha_{h}'] = s[p + f'alpha_{h}']
            row[f'm5_weight_{h}'] = s[p + f'weight_{h}']
            m1 = m1_alpha_by_test_session(M1[h][0], s.subject).get(s.session_id)
            if m1 is None:
                raise ValueError(f'no {M1[h][0]} window with test session {s.session_id}')
            row[f'm1_alpha_{h}'] = m1['alpha']
            row[f'm1_{h}_window_id'] = m1['window_id']
            row[f'm1_{h}_converged'] = m1['converged']
        rows.append(row)
    return pd.DataFrame(rows)


def _stats(x):
    x = np.asarray(x, float)
    n = len(x)
    return n, (x.mean() if n else np.nan), (x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan), \
        (np.median(x) if n else np.nan)


def summary_table(table: pd.DataFrame) -> pd.DataFrame:
    groups = [(f'C{c}', table[table.cluster == c]) for c in sorted(table.cluster.unique())] + [('All', table)]
    rows = []
    for name, g in groups:
        for h in ('action', 'wsls'):
            used = g[f'm5_weight_{h}'] > WEIGHT_EPS
            for model, x, extra in (('M5 full', g.loc[used, f'm5_alpha_{h}'], {'n_weight0': int((~used).sum())}),
                                    (M1[h][1], g[f'm1_alpha_{h}'], {'n_weight0': np.nan})):
                n, mean, sem, med = _stats(x)
                rows.append({'group': name, 'history': h, 'model': model, 'n_used': n, 'mean_alpha': mean,
                             'sem_alpha': sem, 'median_alpha': med, **extra})
    return pd.DataFrame(rows)


def _alpha_panel(ax, table, h, title):
    clusters = sorted(table.cluster.unique())
    groups = [(f'C{c}', table[table.cluster == c], CLUSTER_COLORS[c - 1]) for c in clusters]
    groups.append(('All', table, '#555555'))
    rng = np.random.default_rng(0)
    for i, (name, g, ccol) in enumerate(groups):
        ax.axvspan(i - .45, i + .45, color=ccol, alpha=.07, lw=0)
        for off, key, x_all, used in ((-.18, 'M5', g[f'm5_alpha_{h}'].to_numpy(), (g[f'm5_weight_{h}'] > WEIGHT_EPS).to_numpy()),
                                      (.18, 'M1', g[f'm1_alpha_{h}'].to_numpy(), np.ones(len(g), bool))):
            jit = rng.uniform(-.08, .08, len(x_all))
            col = MODEL_COLORS[key]
            ax.scatter(i + off + jit[used], x_all[used], s=12, color=col, alpha=.45, lw=0)
            ax.scatter(i + off + jit[~used], x_all[~used], s=12, facecolor='none', edgecolor='.6', lw=.7)
            n, mean, sem, _ = _stats(x_all[used])
            if n:
                ax.errorbar(i + off, mean, yerr=0 if np.isnan(sem) else sem, fmt='o', ms=8, color=col,
                            mec='white', mew=1.2, capsize=4, lw=2, zorder=5)
                ax.text(i + off, -.07, f'n={n}', ha='center', va='top', fontsize=7, color=col)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    for lab, (_, _, ccol) in zip(ax.get_xticklabels(), groups):
        lab.set_color(ccol)
        lab.set_fontweight('bold')
    ax.set_xlim(-.6, len(groups) - .4)
    ax.set_ylim(-.12, 1.05)
    ax.axhline(0, color='.85', lw=.6)
    ax.set_ylabel('Learning rate α')
    ax.set_title(title, loc='left', fontsize=12)
    h1 = plt.Line2D([], [], marker='o', ls='', color=MODEL_COLORS['M5'], ms=7, label='M5 full joint model')
    h2 = plt.Line2D([], [], marker='o', ls='', color=MODEL_COLORS['M1'], ms=7, label=M1[h][1])
    h3 = plt.Line2D([], [], marker='o', ls='', mfc='none', mec='.6', ms=5,
                    label=f'M5 weight_{h} ≈ 0 (< 1e-6; α unidentified, excluded)')
    ax.legend(handles=[h1, h2, h3], fontsize=8, frameon=False, loc='upper right', ncol=3,
              bbox_to_anchor=(1, 1.08))


def make_pdf(table: pd.DataFrame, summary: pd.DataFrame, K: int, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out) as pdf:
        fig, axes = plt.subplots(2, 1, figsize=(14, 11))
        fig.subplots_adjust(left=.07, right=.98, top=.84, bottom=.07, hspace=.35)
        fig.suptitle(f'History learning rates α by cluster — K{K} ({len(table)} sessions)', x=.07,
                     ha='left', fontsize=16, weight='bold')
        fig.text(.07, .935, 'ρ ← ρ + α·(U − ρ): larger α = shorter memory (≈ 1/α trials). One dot per session '
                 '(window whose test session it is); big marker = mean ± SEM.\nM5 = '
                 f'{M5_ID} (alpha_action, alpha_wsls); M1 kernels: α = sigmoid(a).\nM5 sessions whose history '
                 'weight is ≈0 (< 1e-6) have no identified α and are drawn hollow, excluded from the mean.',
                 fontsize=9, color='.3', va='top')
        _alpha_panel(axes[0], table, 'action', 'Action history α — M5 full vs sensory_actionHist (M1 action kernel)')
        _alpha_panel(axes[1], table, 'wsls', 'WSLS history α — M5 full vs sensory_wslsHist (M1 stimulus kernel)')
        pdf.savefig(fig, facecolor='white')
        plt.close(fig)

        # Page 2: numbers.
        fig, ax = plt.subplots(figsize=(14, 11))
        ax.axis('off')
        fig.suptitle(f'History learning rates α — summary table (K{K})', x=.05, ha='left',
                     fontsize=16, weight='bold')
        cells, colors = [], []
        for _, r in summary.iterrows():
            cells.append([r.group, r.history, r.model, f'{r.n_used}',
                          '' if np.isnan(r.n_weight0) else f'{int(r.n_weight0)}',
                          '—' if np.isnan(r.mean_alpha) else f'{r.mean_alpha:.3f}', '' if np.isnan(r.sem_alpha) else f'{r.sem_alpha:.3f}',
                          '—' if np.isnan(r.median_alpha) else f'{r.median_alpha:.3f}', f'{1 / r.median_alpha:.1f}' if r.median_alpha > 0 else ''])
            colors.append(['#FBE3D3' if r.model == 'M5 full' else 'white'] * 9)
        tab = ax.table(cellText=cells, cellColours=colors, loc='upper left',
                       colLabels=['Cluster', 'History', 'Model', 'n used', 'n weight≈0 (M5)', 'mean α',
                                  'SEM', 'median α', 'memory ≈ 1/median α'], bbox=[0, .02, 1, .93])
        tab.auto_set_font_size(False)
        tab.set_fontsize(8.5)
        for (r, c), cell in tab.get_celld().items():
            cell.set_width([.07, .08, .2, .08, .13, .1, .08, .1, .16][c])
            if c <= 2:
                cell.set_text_props(ha='left')
        fig.text(.05, .02, 'M5 rows (shaded): mean/median over sessions with that history weight > 1e-6 only. M5 WSLS α is mostly pinned at the bounds (≈1 or ≈0), so its mean is not a typical value. '
                 'Per-session values: K{}_history_alpha_by_cluster_parameters.csv.'.format(K),
                 fontsize=8, color='.3')
        pdf.savefig(fig, facecolor='white')
        plt.close(fig)


def run(root, K=5):
    table = collect(root, K)
    summary = summary_table(table)
    out_dir = root / 'exploration'
    stem = f'K{K}_history_alpha_by_cluster'
    make_pdf(table, summary, K, out_dir / f'{stem}.pdf')
    table.to_csv(out_dir / f'{stem}_parameters.csv', index=False)
    summary.to_csv(out_dir / f'{stem}_summary.csv', index=False)
    print(summary.to_string())
    print('wrote', out_dir / f'{stem}.pdf')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--K', type=int, default=5)
    run(CLUSTER_DIR, p.parse_args().K)
