"""Overlay comparison of two K-means clusterings of the same held-out sessions (visualization only).

Version A: five single-model gains over chance (unit-L2 K-means, 6 mice).
Version B: five M5 model contrasts (unit-L2 K-means, 6 mice).

Reads only the already-exported inputs/tables of both runs; nothing is refitted or re-clustered and no
existing code is imported or modified. Writes to a new folder under clustering/.

Usage:  python -m post_analysis.clustering_version_comparison.k_overlay --k 3
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.titlesize': 9, 'axes.titleweight': 'bold'})

ROOT = Path(__file__).resolve().parents[2]
CLUST = ROOT/'results_post_analysis/expanded_model_comparison/pooled/clustering'
VERSIONS = {
    'single': dict(dir=CLUST/'sliding_window_pattern_exploration_chance_anchored_rowl2_kmeans_five_single_models_6mice',
                   name='Single models', long='Five single-model gains over chance (g = ln2 - L)',
                   ls='-', marker='o', mfc=None),
    'm5': dict(dir=CLUST/'sliding_window_pattern_exploration_zero_anchored_rowl2_kmeans_five_features_m5_6mice',
               name='M5 contrasts', long='Five M5 contrasts (g = L(reduced) - L(full M5))',
               ls='--', marker='s', mfc='white'),
}
OUT_ROOT = CLUST/'comparison_single_models_vs_m5_6mice'
COLORS = ['#4477AA', '#EE6677', '#228833', '#AA3377', '#CCBB44', '#66CCEE']   # same as the K-reports
UNRESOLVED = '#BBBBBB'
MICE = ['MC06', 'MC07', 'MC08', 'YH24LG', 'MC16', 'MC17']
MOUSE_COLORS = ['#52677e', '#bf8f66', '#819c91', '#9a82ac', '#c9b458', '#5f8fb4']
FEATURES = ['sensory', 'action_history_total', 'wsls_history_total', 'dynamic_context_total', 'internal_bias']
FEAT_LABELS = ['Sensory', 'Action\nhistory', 'WSLS\nhistory', 'Dynamic\ncontext', 'Internal\nbias']
VKEYS = ('single', 'm5')


def ccol(c):
    return COLORS[int(c) - 1] if c >= 1 else UNRESOLVED


def style(v, c):
    s = VERSIONS[v]
    return dict(color=ccol(c), ls=s['ls'], marker=s['marker'], mfc=s['mfc'] or ccol(c), mec=ccol(c),
                ms=3.5, lw=1.3)


def version_legend(ax, loc='best', **kw):
    h = [Line2D([], [], color='k', ls=VERSIONS[v]['ls'], marker=VERSIONS[v]['marker'],
                mfc=VERSIONS[v]['mfc'] or 'k', ms=4, label=VERSIONS[v]['name']) for v in VKEYS]
    ax.legend(handles=h, loc=loc, fontsize=6.5, frameon=False, **kw)


def cluster_legend(fig, k, y=0.955):
    h = [Line2D([], [], color=COLORS[i], lw=4, label=f'C{i + 1}') for i in range(k)]
    h += [Line2D([], [], color='k', ls=VERSIONS[v]['ls'], marker=VERSIONS[v]['marker'],
                 mfc=VERSIONS[v]['mfc'] or 'k', ms=4, label=VERSIONS[v]['name']) for v in VKEYS]
    fig.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, y), ncol=len(h), frameon=False, fontsize=7.5)


def header(fig, k, title, sub=''):
    fig.suptitle(f'K={k}: {title}', x=0.03, ha='left', fontsize=13, fontweight='bold', y=0.995)
    if sub:
        fig.text(0.03, 0.968, sub, fontsize=7.5, color='#555555', va='top')


# --------------------------------------------------------------------------- data
class Data:
    def __init__(self, k):
        self.k = k
        self.t, self.labels, self.signed, self.z = {}, {}, {}, {}
        for v in VKEYS:
            d = VERSIONS[v]['dir']
            self.t[v] = d/'05_cluster_tables'
            ro = pd.read_csv(self.t[v]/f'K{k}_page4_heatmap_row_order.csv')
            self.labels[v] = ro.set_index('session_id')[['subject', 'cluster_label', 'row']]
            self.signed[v] = pd.read_csv(d/'01_clustering_input/signed_feature_values.csv').set_index('session_id')
            self.z[v] = pd.read_csv(d/'01_clustering_input/normalized_feature_values.csv').set_index('session_id')
        shared = self.labels['single'].index.intersection(self.labels['m5'].index)
        self.shared = shared
        self.only = {v: sorted(set(self.labels[v].index) - set(shared)) for v in VKEYS}
        self.a = self.labels['single'].loc[shared, 'cluster_label'].to_numpy()
        self.b = self.labels['m5'].loc[shared, 'cluster_label'].to_numpy()
        self.subject = self.labels['single'].loc[shared, 'subject'].to_numpy()
        self.observed = pd.read_csv(self.t['single']/'observed_session_metrics.csv').set_index('session_id')

    def table(self, v, name):
        return pd.read_csv(self.t[v]/f'K{self.k}_{name}.csv')


# --------------------------------------------------------------------------- page 1: agreement
def page_agreement(D):
    k = D.k
    fig = plt.figure(figsize=(14, 8.5))
    header(fig, k, 'cluster agreement between the two clustering versions',
           f'{len(D.shared)} sessions clustered in both versions. Rows/columns = cluster numbers as in each '
           'K-report (C1 = highest median signed sensory gain).')
    gs = fig.add_gridspec(2, 3, left=0.06, right=0.97, top=0.88, bottom=0.08, hspace=0.45, wspace=0.35)
    ct = pd.crosstab(pd.Series(D.a, name='single'), pd.Series(D.b, name='m5')).reindex(
        index=range(1, k + 1), columns=range(1, k + 1), fill_value=0)
    for j, (mat, ttl, fmt) in enumerate([
            (ct.to_numpy(), 'Session counts', '{:.0f}'),
            (ct.div(ct.sum(axis=1), axis=0).to_numpy(), 'Row-normalized: where single-model\nclusters go in M5', '{:.2f}'),
            (ct.div(ct.sum(axis=0), axis=1).to_numpy(), 'Column-normalized: where M5 clusters\ncame from in single models', '{:.2f}')]):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(mat, cmap='Blues', vmin=0, vmax=mat.max() if j == 0 else 1)
        for (r, c), val in np.ndenumerate(mat):
            ax.text(c, r, fmt.format(val), ha='center', va='center', fontsize=9,
                    color='white' if val > (mat.max() if j == 0 else 1) * 0.6 else 'black')
        ax.set_xticks(range(k), [f'C{i + 1}\n(n={ct.sum(axis=0).iloc[i]})' for i in range(k)])
        ax.set_yticks(range(k), [f'C{i + 1} (n={ct.sum(axis=1).iloc[i]})' for i in range(k)])
        for t, c in zip(ax.get_xticklabels(), COLORS): t.set_color(c)
        for t, c in zip(ax.get_yticklabels(), COLORS): t.set_color(c)
        ax.set_xlabel('M5 contrasts clustering'); ax.set_ylabel('Single-models clustering'); ax.set_title(ttl)
        ax.spines[:].set_visible(False)

    ari, nmi = adjusted_rand_score(D.a, D.b), normalized_mutual_info_score(D.a, D.b)
    same = (D.a == D.b).mean()
    ax = fig.add_axes([0.03, 0.08, 0.25, 0.36]); ax.axis('off')
    lines = [f'Sessions in both versions: {len(D.shared)}',
             f'Single-models only: {len(D.only["single"])}   M5 only: {len(D.only["m5"])}',
             *[f'   {s[:4]} {s[-15:]}' for s in D.only['m5'] + D.only['single']],
             '', f'Same cluster number: {same * 100:.1f}%  ({(D.a == D.b).sum()}/{len(D.a)})',
             f'Adjusted Rand index: {ari:.3f}', f'Normalized mutual information: {nmi:.3f}', '',
             'Single models:', '  ' + VERSIONS['single']['long'], 'M5 contrasts:', '  ' + VERSIONS['m5']['long'],
             '', 'Both: clamp g+ = max(0, g), row unit-L2, K-means', '(n_init 50, same seed), C1 = most sensory.']
    ax.text(0, 1, '\n'.join(lines), va='top', fontsize=7.5, family='monospace', wrap=True)

    ax = fig.add_subplot(gs[1, 1])
    rows = [(m, (D.a[D.subject == m] == D.b[D.subject == m]).mean(), (D.subject == m).sum()) for m in MICE]
    ax.bar(range(len(rows)), [r[1] for r in rows], color=MOUSE_COLORS)
    for i, r in enumerate(rows): ax.text(i, r[1] + 0.01, f'{r[1]:.2f}\nn={r[2]}', ha='center', fontsize=6.5)
    ax.set_xticks(range(len(rows)), [r[0] for r in rows]); ax.set_ylim(0, 1.12)
    ax.set_ylabel('Fraction of sessions with same cluster'); ax.set_title('Agreement per mouse')
    ax.axhline(same, color='k', lw=0.8, ls=':')

    ax = fig.add_subplot(gs[1, 2])
    x = np.arange(k); w = 0.38
    for j, (v, lab) in enumerate([('single', D.a), ('m5', D.b)]):
        cnt = [(lab == c).sum() for c in range(1, k + 1)]
        ax.bar(x + (j - 0.5) * w, cnt, w, color=COLORS[:k], alpha=1 if j == 0 else 0.45,
               edgecolor=COLORS[:k], hatch=None if j == 0 else '//', label=VERSIONS[v]['name'])
        for xi, c in zip(x, cnt): ax.text(xi + (j - 0.5) * w, c + 1, str(c), ha='center', fontsize=7)
    ax.set_xticks(x, [f'C{i + 1}' for i in range(k)]); ax.set_ylabel('Sessions'); ax.set_title('Cluster sizes')
    ax.legend(fontsize=7, frameon=False)
    return fig


# --------------------------------------------------------------------------- page 2: fingerprint
FP_METRICS = [('balanced_accuracy', 'Balanced accuracy'), ('common_accuracy', 'Common accuracy'),
              ('rare_accuracy', 'Rare accuracy'), ('block_context_shift', 'Context shift\n(P long, long-short)'),
              ('rare_accuracy_cost', 'Common-rare\naccuracy cost'), ('adjusted_rapid_S2L_recovery', 'S2L recovery'),
              ('adjusted_rapid_L2S_recovery', 'L2S recovery'), ('mean_rt', 'Mean RT (s)')]


def _equal_mouse(df, col, lab):
    """Average within mouse, then over the mice that have the cluster; SEM across mice."""
    per = df.assign(c=lab).groupby(['c', 'subject'])[col].mean().reset_index()
    g = per.groupby('c')[col]
    return g.mean(), g.sem().fillna(0), g.count()


def page_fingerprint(D):
    k = D.k
    fig = plt.figure(figsize=(14, 9.5))
    header(fig, k, 'cluster fingerprints, both versions',
           'Solid bars = single-models clustering, hatched = M5 contrasts clustering. Observed metrics: '
           'mean within mouse, then mean of mice (error = SEM across mice). Same sessions as each report.')
    cluster_legend(fig, k, 0.95)
    gs = fig.add_gridspec(3, 4, left=0.05, right=0.98, top=0.9, bottom=0.06, hspace=0.6, wspace=0.35)
    lab = {v: D.labels[v]['cluster_label'] for v in VKEYS}
    obs = {v: D.observed.loc[lab[v].index].assign(subject=D.labels[v]['subject']) for v in VKEYS}
    x = np.arange(k); w = 0.38
    for i, (col, ttl) in enumerate(FP_METRICS):
        ax = fig.add_subplot(gs[i // 4, i % 4])
        for j, v in enumerate(VKEYS):
            m, s, _ = _equal_mouse(obs[v], col, lab[v].to_numpy())
            m, s = m.reindex(range(1, k + 1)), s.reindex(range(1, k + 1))
            ax.bar(x + (j - 0.5) * w, m, w, yerr=s, color=COLORS[:k], alpha=1 if j == 0 else 0.45,
                   edgecolor=COLORS[:k], hatch=None if j == 0 else '//', error_kw=dict(lw=0.8, capsize=2))
        ax.set_xticks(x, [f'C{c + 1}' for c in x]); ax.set_title(ttl)
    # mouse support counts
    for j, v in enumerate(VKEYS):
        ax = fig.add_subplot(gs[2, j * 2:(j + 1) * 2])
        ct = pd.crosstab(D.labels[v]['cluster_label'], D.labels[v]['subject']).reindex(
            index=range(1, k + 1), columns=MICE, fill_value=0)
        ax.imshow(ct.to_numpy(), cmap='Blues', aspect='auto')
        for (r, c), val in np.ndenumerate(ct.to_numpy()):
            ax.text(c, r, val, ha='center', va='center', fontsize=8,
                    color='white' if val > ct.to_numpy().max() * 0.6 else 'black')
        ax.set_xticks(range(len(MICE)), MICE); ax.set_yticks(range(k), [f'C{i + 1}' for i in range(k)])
        ax.set_title(f'Mouse/session support: {VERSIONS[v]["name"]}'); ax.spines[:].set_visible(False)
    return fig


# --------------------------------------------------------------------------- page 3: profiles under both partitions
def page_profiles(D):
    k = D.k
    fig = plt.figure(figsize=(14, 8.5))
    header(fig, k, 'gain profiles of each feature set under both partitions',
           'Each row uses ONE feature set (top: single-model gains; bottom: M5 contrasts). Solid = sessions grouped by '
           'single-models clusters, dashed = grouped by M5 clusters. Close lines = the partitions describe the same groups.')
    cluster_legend(fig, k, 0.945)
    gs = fig.add_gridspec(2, 2, left=0.06, right=0.98, top=0.88, bottom=0.08, hspace=0.45, wspace=0.2)
    x = np.arange(len(FEATURES))
    for r, fv in enumerate(VKEYS):
        for cidx, (src, ttl, yl) in enumerate([(D.signed[fv], 'Signed gain g', 'nats/trial'),
                                                (D.z[fv], 'Normalized unit-L2 direction z', 'unitless')]):
            ax = fig.add_subplot(gs[r, cidx])
            for j, pv in enumerate(VKEYS):
                lab = D.labels[pv]['cluster_label'].loc[D.shared]
                vals = src.loc[D.shared, FEATURES]
                for c in range(1, k + 1):
                    sel = vals[(lab == c).to_numpy()]
                    m, s = sel.mean(), sel.sem()
                    ax.errorbar(x + (j - 0.5) * 0.12 + (c - (k + 1) / 2) * 0.03, m, s, capsize=1.5,
                                elinewidth=0.7, **style(pv, c))
            ax.axhline(0, color='#999999', lw=0.6)
            ax.set_xticks(x, FEAT_LABELS); ax.set_ylabel(yl)
            ax.set_title(f'{VERSIONS[fv]["name"]} features: {ttl}')
            if r == 0 and cidx == 0: version_legend(ax, title='grouped by')
    return fig


# --------------------------------------------------------------------------- page 4a/4b: heatmaps
WARM = ListedColormap(plt.get_cmap('RdBu_r')(np.linspace(.5, 1, 256)))   # NLL colour map of the K-reports


def load_page4_inputs(D):
    """Every matrix shown on page 4 of either report, indexed by session_id (cached on D).

    Uses the existing loaders read-only: the 22-model six-mice registry (Figure-25 per-session NLLs) and each
    run's own gain-input NLL columns and M5 weights from 01_clustering_input/window_metrics_parameters.csv.
    """
    if hasattr(D, 'p4'):
        return D.p4
    from post_analysis.cluster_report_pages import model_nll, pages
    from post_analysis.chance_gain_l2_kmeans_five_single_6mice import core as single_core
    from post_analysis.m5_unit_l2_kmeans_five_features_6mice import core as m5_core
    reg = model_nll.SIX_MICE
    raw = {v: pd.read_csv(VERSIONS[v]['dir']/'01_clustering_input/window_metrics_parameters.csv') for v in VKEYS}
    nll22 = model_nll.aligned(raw['m5'], registry=reg)
    nll22.index = raw['m5'].session_id.to_numpy()
    p4 = dict(panels={})
    p4['panels']['sel'] = dict(title='Held-out NLL:\nselected models', kind='nll',
                               df=nll22[list(reg.selected)], labels=[reg.label[m] for m in reg.selected])
    p4['panels']['all'] = dict(title=f'Held-out NLL:\nall {len(reg.all)} models (Figure 25)', kind='nll',
                               df=nll22[list(reg.all)], labels=[reg.label[m] for m in reg.all])
    for v, core, ttl in [('single', single_core, 'Held-out NLL:\nsingle models'),
                         ('m5', m5_core, 'Held-out NLL:\nM5 gain-input')]:
        df = raw[v].set_index('session_id')[[f'nll__{m}' for m in core.MODELS]]
        ids = [reg.by_directory[m] for m in core.MODELS]
        np.testing.assert_allclose(df.loc[nll22.index].to_numpy(), nll22[ids].to_numpy(), atol=1e-12, rtol=0)
        p4['panels'][f'nll_{v}'] = dict(title=ttl, kind='nll', df=df, labels=[reg.label[i] for i in ids])
    for v in VKEYS:
        p4['panels'][f'g_{v}'] = dict(title=f'{VERSIONS[v]["name"]}:\nsigned gain g', kind='g',
                                      df=D.signed[v][FEATURES], labels=FEAT_LABELS)
        p4['panels'][f'z_{v}'] = dict(title=f'{VERSIONS[v]["name"]}:\nnormalized profile z', kind='z',
                                      df=D.z[v][FEATURES], labels=FEAT_LABELS)
    w = pages.m5_weights(raw['m5'])
    p4['panels']['w'] = dict(title='Fitted M5\nweights, w', kind='w', labels=list(pages.WEIGHT_TICKS),
                             df=pd.DataFrame(w, index=raw['m5'].session_id.to_numpy()))
    nll_vals = np.concatenate([p['df'].to_numpy().ravel() for p in p4['panels'].values() if p['kind'] == 'nll'])
    p4['nll_range'] = (np.nanmin(nll_vals), np.nanmax(nll_vals))
    D.p4 = p4
    return p4


def page_heatmap(D, sort_by):
    k = D.k
    other = 'm5' if sort_by == 'single' else 'single'
    P = load_page4_inputs(D)['panels']
    lo, hi = D.p4['nll_range']
    order = D.labels[sort_by].loc[D.shared].sort_values(['cluster_label', 'row']).index
    n = len(order)
    lab = {v: D.labels[v].loc[order, 'cluster_label'].to_numpy() for v in VKEYS}
    agree = lab['single'] == lab['m5']
    seq = ['sel', 'all', f'nll_{sort_by}', f'nll_{other}', f'g_{sort_by}', f'z_{sort_by}',
           f'g_{other}', f'z_{other}', 'w']
    STRIP, GAP = 0.7, 1.6
    # grid: [strip sort][strip other][match][gap] then panels separated by gaps, then [mouse]
    widths = [STRIP, STRIP, STRIP, GAP]
    for key in seq:
        widths += [P[key]['df'].shape[1], GAP]
    widths += [STRIP]
    total = sum(widths)
    fig = plt.figure(figsize=(3.2 + total * 0.33, 16))
    header(fig, k, f'session heatmaps sorted by the {VERSIONS[sort_by]["name"]} clustering (all page-4 panels of both reports)',
           f'{n} sessions in both versions. Row order (cluster, then within-cluster order) from the {VERSIONS[sort_by]["name"]} '
           f'K{k} report page 4, applied to every panel. Black lines = {VERSIONS[sort_by]["name"]} cluster boundaries. '
           '"Match": black = the two versions give a different cluster number. All NLL panels share one colour scale.')
    gs = fig.add_gridspec(1, len(widths), width_ratios=widths, left=1.6 / fig.get_figwidth(), right=0.99,
                          top=0.9, bottom=0.36, wspace=0)
    bounds = np.flatnonzero(np.diff(lab[sort_by])) + 0.5
    cmap_c = ListedColormap(COLORS[:k])
    axes = []

    def strip(i, vals, ttl, cmap, vmin, vmax):
        ax = fig.add_subplot(gs[i])
        ax.imshow(vals[:, None], aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
        ax.set_xticks([0], [ttl], rotation=90, fontsize=8); ax.set_yticks([]); ax.tick_params(length=0)
        ax.spines[:].set_visible(False); axes.append(ax)
        return ax

    ax = strip(0, lab[sort_by], f'{VERSIONS[sort_by]["name"]} cluster', cmap_c, 1, k)
    for c in range(1, k + 1):
        rows = np.flatnonzero(lab[sort_by] == c)
        ax.text(-1.5, rows.mean(), f'C{c}\nn={len(rows)}', ha='right', va='center', color=COLORS[c - 1],
                fontsize=10, fontweight='bold')
    strip(1, lab[other], f'{VERSIONS[other]["name"]} cluster', cmap_c, 1, k)
    strip(2, (~agree).astype(float), 'Match', ListedColormap(['white', 'black']), 0, 1)

    nll_im = None
    for j, key in enumerate(seq):
        p = P[key]
        ax = fig.add_subplot(gs[4 + 2 * j]); axes.append(ax)
        m = p['df'].loc[order].to_numpy(float)
        if p['kind'] == 'nll':
            im = ax.imshow(m, aspect='auto', cmap=WARM, vmin=lo, vmax=hi, interpolation='nearest'); nll_im = im
        elif p['kind'] == 'g':
            lim = np.nanmax(np.abs(p['df'].to_numpy()))
            im = ax.imshow(m, aspect='auto', cmap='RdBu_r', vmin=-lim, vmax=lim, interpolation='nearest')
        elif p['kind'] == 'z':
            im = ax.imshow(m, aspect='auto', cmap='viridis', vmin=0, vmax=1, interpolation='nearest')
        else:
            im = ax.imshow(m, aspect='auto', cmap='cividis', vmin=0, vmax=1, interpolation='nearest')
        ax.set_yticks([]); ax.set_title(p['title'], fontsize=9, loc='left')
        ax.set_xticks(range(m.shape[1]), [l.replace('\n', ' ') for l in p['labels']], rotation=90, fontsize=7.5)
        if p['kind'] != 'nll':
            pos = ax.get_position()
            cax = fig.add_axes([pos.x0, 0.05, pos.width, 0.008])
            fig.colorbar(im, cax=cax, orientation='horizontal').ax.tick_params(labelsize=6.5)
            cax.set_xlabel({'g': 'nats/trial', 'z': 'unit-L2 direction', 'w': 'weight (row sums to 1)'}[p['kind']],
                           fontsize=7)
    # one shared NLL colour bar under the four NLL panels
    first, last = axes[3].get_position(), axes[6].get_position()
    cax = fig.add_axes([first.x0, 0.05, last.x1 - first.x0, 0.008])
    fig.colorbar(nll_im, cax=cax, orientation='horizontal').ax.tick_params(labelsize=7)
    cax.set_xlabel(f'Mean held-out NLL (nats/trial), one scale for all NLL panels; chance = ln 2 = {np.log(2):.3f}',
                   fontsize=8)
    subj = D.labels[sort_by].loc[order, 'subject'].map({m: i for i, m in enumerate(MICE)}).to_numpy()
    strip(len(widths) - 1, subj, 'Mouse', ListedColormap(MOUSE_COLORS), 0, len(MICE) - 1)
    for ax in axes:
        for b in bounds: ax.axhline(b, color='black', lw=1.4)
    h = [Line2D([], [], color=c, lw=6, label=m) for m, c in zip(MICE, MOUSE_COLORS)]
    fig.legend(handles=h, loc='upper right', bbox_to_anchor=(0.99, 0.955), ncol=6, frameon=False, fontsize=9)
    txt = []
    for c in range(1, k + 1):
        sel = lab[sort_by] == c
        comp = ', '.join(f'C{o}: {(lab[other][sel] == o).sum()}' for o in range(1, k + 1))
        txt.append(f'{VERSIONS[sort_by]["name"]} C{c} (n={sel.sum()}) -> {VERSIONS[other]["name"]} {comp}')
    fig.text(0.6 / fig.get_figwidth(), 0.005, '\n'.join(txt) + f'\nSame cluster number: {agree.sum()}/{n} ({agree.mean() * 100:.1f}%)',
             fontsize=9, family='monospace', va='bottom')
    return fig


# --------------------------------------------------------------------------- page 5: choice behaviour
def page_choice(D):
    k = D.k
    T = {v: D.table(v, 'choice_behavior_plotted') for v in VKEYS}
    fig = plt.figure(figsize=(14, 15))
    header(fig, k, 'choice behavior overlay',
           'Values as plotted on report page 5 (pooled held-out choices; error bars/bands = SEM). '
           'Solid/filled = single-models clusters; dashed/open = M5 clusters. Psychometric points only (no fitted curves).')
    cluster_legend(fig, k, 0.958)
    gs = fig.add_gridspec(5, 4, left=0.05, right=0.98, top=0.93, bottom=0.03, hspace=0.5, wspace=0.28)
    for i, p in enumerate(['All blocks', 'Neutral block', 'Short block', 'Long block']):
        ax = fig.add_subplot(gs[0, i])
        for v in VKEYS:
            t = T[v][T[v].panel == p]
            for c in range(1, k + 1):
                s = t[t.cluster_label == c].sort_values('duration_s')
                ax.errorbar(s.duration_s, s['mean'], s['sem'], capsize=1.5, elinewidth=0.6, **style(v, c))
        ax.axhline(0.5, color='#999', lw=0.6, ls='-.'); ax.set_ylim(0, 1.02)
        ax.set_title(p); ax.set_xlabel('Stimulus duration (s)'); ax.set_ylabel('P(choose long)')
    # short vs long block per cluster: two lines (short/long block), version as style
    for c in range(1, k + 1):
        ax = fig.add_subplot(gs[1, (c - 1) % 4] if k <= 4 else gs[1, (c - 1) % 4])
        for v in VKEYS:
            t = T[v][T[v].panel == f'Cluster {c}: short vs long block']
            for tr, alpha in [('Short block', 0.5), ('Long block', 1.0)]:
                s = t[t.trace.str.startswith(tr)].sort_values('duration_s')
                st = style(v, c); st['alpha'] = alpha
                ax.errorbar(s.duration_s, s['mean'], s['sem'], capsize=1.5, elinewidth=0.6, **st)
        ax.axhline(0.5, color='#999', lw=0.6, ls='-.'); ax.set_ylim(0, 1.02)
        ax.set_title(f'C{c}: short (faint) vs long block'); ax.set_xlabel('Stimulus duration (s)')
        ax.set_ylabel('P(choose long)')
    trans = ['Short to Long - short trials', 'Short to Long - long trials',
             'Long to Short - short trials', 'Long to Short - long trials']
    for i, p in enumerate(trans):
        ax = fig.add_subplot(gs[2 + i // 2, (i % 2) * 2:(i % 2) * 2 + 2])
        for v in VKEYS:
            t = T[v][T[v].panel == p]
            for c in range(1, k + 1):
                s = t[t.cluster_label == c].sort_values('rel')
                st = style(v, c); st['ms'] = 0
                for seg in (s[s.rel < 0], s[s.rel > 0]):
                    ax.plot(seg.rel, seg['mean'], **st)
                    if v == 'single':
                        ax.fill_between(seg.rel, seg['mean'] - seg['sem'], seg['mean'] + seg['sem'],
                                        color=ccol(c), alpha=0.12, lw=0)
        ax.axvline(0, color='k', ls=':', lw=0.8); ax.set_title(p)
        ax.set_xlabel('Trial relative to adjusted block transition'); ax.set_ylabel('P(correct)')
    for i, p in enumerate(['Rare long trial (in short block)', 'Rare short trial (in long block)']):
        ax = fig.add_subplot(gs[4, i * 2:i * 2 + 2])
        for v in VKEYS:
            t = T[v][T[v].panel == p]
            for c in range(1, k + 1):
                s = t[t.cluster_label == c].sort_values('rel')
                ax.errorbar(s.rel + (0.04 if v == 'm5' else 0), s['mean'], s['sem'], capsize=1.5,
                            elinewidth=0.6, **style(v, c))
        ax.set_xticks([-2, -1, 0, 1, 2], ['-2', '-1', 'rare', '+1', '+2']); ax.axvline(0, color='k', ls=':', lw=0.8)
        ax.set_title(p); ax.set_ylabel('P(correct)')
    return fig


# --------------------------------------------------------------------------- page 6: RT by duration
def page_rt_duration(D):
    k = D.k
    T = {v: D.table(v, 'rt_duration_binned_extended') for v in VKEYS}
    conds = list(dict.fromkeys(T['single'].condition))
    fig = plt.figure(figsize=(14, 13))
    header(fig, k, 'reaction time vs stimulus duration overlay',
           'Mean latency +/- SEM per duration bin (short-category and long-category bins drawn as separate segments). '
           'Solid/filled = single-models clusters; dashed/open = M5 clusters.')
    cluster_legend(fig, k, 0.958)
    gs = fig.add_gridspec(4, 4, left=0.05, right=0.98, top=0.93, bottom=0.04, hspace=0.45, wspace=0.28)
    for i, cond in enumerate(conds):
        ax = fig.add_subplot(gs[i // 4, i % 4])
        for v in VKEYS:
            t = T[v][T[v].condition == cond]
            for c in range(1, k + 1):
                for cat in (0, 1):
                    s = t[(t.cluster_label == c) & (t.category_long == cat)].sort_values('isi_mean')
                    ax.errorbar(s.isi_mean, s.latency_mean, s.latency_sem, capsize=1.2, elinewidth=0.5, **style(v, c))
        ax.set_title(cond); ax.set_xlabel('Stimulus duration (s)'); ax.set_ylabel('RT (s)')
    return fig


# --------------------------------------------------------------------------- page 7: RT mean per condition
def page_rt_mean(D):
    k = D.k
    T = {v: D.table(v, 'rt_condition_summary') for v in VKEYS}
    conds = list(dict.fromkeys(T['single'].condition))
    fig = plt.figure(figsize=(14, 8))
    header(fig, k, 'mean reaction time per condition',
           'Mean +/- SEM over trials. Per condition: solid bars = single-models clusters C1..CK, hatched = M5 clusters C1..CK.')
    cluster_legend(fig, k, 0.95)
    ax = fig.add_axes([0.05, 0.22, 0.93, 0.66])
    w = 0.9 / (2 * k)
    for i, cond in enumerate(conds):
        for j, v in enumerate(VKEYS):
            t = T[v][T[v].condition == cond].set_index('cluster_label')
            for c in range(1, k + 1):
                if c not in t.index: continue
                xx = i - 0.45 + w / 2 + (j * k + c - 1) * w
                ax.bar(xx, t.loc[c, 'mean'], w, yerr=t.loc[c, 'sem'], color=ccol(c), alpha=1 if j == 0 else 0.45,
                       edgecolor=ccol(c), hatch=None if j == 0 else '//', error_kw=dict(lw=0.6, capsize=1.2))
        ax.axvline(i + 0.5, color='#eeeeee', lw=0.6)
    ax.set_xticks(range(len(conds)), conds, rotation=35, ha='right'); ax.set_ylabel('Mean RT (s)')
    ax.set_xlim(-0.5, len(conds) - 0.5)
    return fig


# --------------------------------------------------------------------------- page 8: RT transitions
def page_rt_transitions(D):
    k = D.k
    T = {v: D.table(v, 'rt_transition_summary') for v in VKEYS}
    panels = list(dict.fromkeys(T['single'].panel))
    fig = plt.figure(figsize=(14, 12))
    header(fig, k, 'reaction time around block transitions overlay',
           'Mean RT +/- SEM (band shown for single-models only). Solid = single-models clusters; dashed = M5 clusters.')
    cluster_legend(fig, k, 0.958)
    gs = fig.add_gridspec(3, 4, left=0.05, right=0.98, top=0.93, bottom=0.05, hspace=0.45, wspace=0.28)
    outcomes = ['All outcomes', 'Reward', 'Punish']
    kinds = [p for p in dict.fromkeys(p.split('\n')[0] for p in panels)]
    for r, out in enumerate(outcomes):
        for cidx, kd in enumerate(kinds):
            p = f'{kd}\n{out}'
            ax = fig.add_subplot(gs[r, cidx])
            for v in VKEYS:
                t = T[v][T[v].panel == p]
                for c in range(1, k + 1):
                    s = t[t.cluster_label == c].sort_values('rel')
                    st = style(v, c); st['ms'] = 0
                    for seg in (s[s.rel < 0], s[s.rel >= 0]):
                        ax.plot(seg.rel, seg['mean'], **st)
                        if v == 'single':
                            ax.fill_between(seg.rel, seg['mean'] - seg['sem'], seg['mean'] + seg['sem'],
                                            color=ccol(c), alpha=0.12, lw=0)
            ax.axvline(0, color='k', ls=':', lw=0.8); ax.set_title(p.replace('\n', ' | '), fontsize=8)
            ax.set_xlabel('Trial relative to block transition'); ax.set_ylabel('RT (s)')
    return fig


# --------------------------------------------------------------------------- page 9: strategy over time
def page_strategy_time(D):
    k = D.k
    chron = {v: D.table(v, 'page9_session_chronology') for v in VKEYS}
    pooled = {v: D.table(v, 'page9_sliding_cluster_rates_pooled') for v in VKEYS}
    permouse = {v: D.table(v, 'page9_sliding_cluster_rates_per_mouse') for v in VKEYS}
    fig = plt.figure(figsize=(14, 14))
    header(fig, k, 'strategy over time, both versions',
           'A: each held-out session in chronological order; per mouse the upper strip = single-models cluster, lower strip = '
           'M5 cluster, grey = unresolved/absent. B/C: 20% sliding-window cluster rates (solid = single models, dashed = M5).')
    cluster_legend(fig, k, 0.958)
    gs = fig.add_gridspec(3, 1, left=0.11, right=0.98, top=0.93, bottom=0.04, hspace=0.3, height_ratios=[1.3, 1, 1])
    ax = fig.add_subplot(gs[0])
    nmax = max(c.session_number.max() for c in chron.values())
    y = 0; yt = []
    for m in MICE:
        for j, v in enumerate(VKEYS):
            s = chron[v][chron[v].subject == m]
            for _, r in s.iterrows():
                ax.add_patch(plt.Rectangle((r.session_number - 0.5, y), 0.95, 0.9, color=ccol(r.cluster_label), lw=0))
            ax.text(s.session_number.max() + 1, y + 0.45, VERSIONS[v]['name'], fontsize=6, va='center')
            y += 1
        a = chron['single'][chron['single'].subject == m].set_index('session_id').cluster_label
        b = chron['m5'][chron['m5'].subject == m].set_index('session_id').cluster_label
        sh = a.index.intersection(b.index)
        yt.append((y - 1, f'{m}  ({(a[sh] == b[sh]).mean() * 100:.0f}% same)'))
        y += 0.8
    ax.set_xlim(0, nmax + 7); ax.set_ylim(y, -0.3)
    ax.set_yticks([t[0] for t in yt], [t[1] for t in yt], fontsize=7.5)
    ax.set_xlabel('Held-out session number (chronological within each mouse)'); ax.spines[:].set_visible(False)
    ax.set_title('A  Strategy of each held-out session', loc='left')

    ax = fig.add_subplot(gs[1])
    for v in VKEYS:
        t = pooled[v]
        for c in range(1, k + 1):
            s = t[t.cluster_label == c].sort_values('center_percent')
            ax.plot(s.center_percent, s.fraction, **style(v, c))
    ax.set_ylim(0, 1); ax.set_xlabel('Window centre (% progress through each mouse\'s held-out sessions)')
    ax.set_ylabel('Fraction of sessions'); ax.set_title('B  Pooled over mice (equal-mouse), 20% sliding window', loc='left')

    sub = gs[2].subgridspec(1, len(MICE), wspace=0.25)
    for i, m in enumerate(MICE):
        ax = fig.add_subplot(sub[i])
        for v in VKEYS:
            t = permouse[v][permouse[v].subject == m]
            for c in range(1, k + 1):
                s = t[t.cluster_label == c].sort_values('center_session')
                st = style(v, c); st['ms'] = 2
                ax.plot(s.center_session, s.fraction, **st)
        ax.set_ylim(0, 1); ax.set_title(('C  ' if i == 0 else '') + m, fontsize=8); ax.set_xlabel('Window centre session')
        if i == 0: ax.set_ylabel('Fraction')
    return fig


# --------------------------------------------------------------------------- page 10: sequence dynamics
SEQ_TITLES = {'E': 'C-C-C: rewarded vs punished common', 'F': 'C-C-R-C: pre / rare / post',
              'G': 'C-C-R: rewarded vs punished common'}


def page_sequence(D):
    k = D.k
    S = {v: D.table(v, 'page10_sequence_summary') for v in VKEYS}
    Df = {v: D.table(v, 'page10_sequence_differences') for v in VKEYS}
    fig = plt.figure(figsize=(14, 11))
    header(fig, k, 'sequence dynamics overlay',
           'Mean P(correct) +/- SEM by window centre (values from report page 10). Solid = single-models clusters; '
           'dashed = M5 clusters. Bottom row: within-cluster differences.')
    cluster_legend(fig, k, 0.955)
    gs = fig.add_gridspec(3, 3, left=0.05, right=0.98, top=0.92, bottom=0.05, hspace=0.45, wspace=0.25)
    pos = {('E', 'rewarded_common'): (0, 0), ('E', 'punished_common'): (0, 1), ('F', 'pre'): (1, 0),
           ('F', 'rare'): (1, 1), ('F', 'post'): (1, 2)}  # G: both traces in row 0, col 2
    for (p, tr), rc in pos.items():
        ax = fig.add_subplot(gs[rc])
        for v in VKEYS:
            t = S[v][(S[v].panel == p) & (S[v].trace == tr)]
            for c in range(1, k + 1):
                s = t[t.cluster_label == c].sort_values('window_center')
                ax.errorbar(s.window_center, s['mean'], s['sem'], capsize=1.2, elinewidth=0.5, **style(v, c))
        ax.set_title(f'{p}: {SEQ_TITLES[p]} | {tr}', fontsize=8); ax.set_xlabel('Window centre (trial in block)')
        ax.set_ylabel('P(correct)')
    ax = fig.add_subplot(gs[0, 2])
    for v in VKEYS:
        for tr, alpha in [('rewarded_common', 0.45), ('punished_common', 1.0)]:
            t = S[v][(S[v].panel == 'G') & (S[v].trace == tr)]
            for c in range(1, k + 1):
                s = t[t.cluster_label == c].sort_values('window_center')
                st = style(v, c); st['alpha'] = alpha
                ax.errorbar(s.window_center, s['mean'], s['sem'], capsize=1.2, elinewidth=0.5, **st)
    ax.set_title(f'G: {SEQ_TITLES["G"]} (faint = rewarded)', fontsize=8); ax.set_xlabel('Window centre (trial in block)')
    ax.set_ylabel('P(correct)')
    for i, (p, met) in enumerate([('E', 'punished_minus_rewarded'), ('F', 'post_minus_pre'), ('G', 'punished_minus_rewarded')]):
        ax = fig.add_subplot(gs[2, i])
        for v in VKEYS:
            t = Df[v][(Df[v].panel == p) & (Df[v].metric == met)]
            for c in range(1, k + 1):
                s = t[t.cluster_label == c].sort_values('window_center')
                ax.errorbar(s.window_center, s['mean'], s['sem'], capsize=1.2, elinewidth=0.5, **style(v, c))
        ax.axhline(0, color='#999', lw=0.6); ax.set_title(f'{p}: {met.replace("_", " ")}', fontsize=8)
        ax.set_xlabel('Window centre (trial in block)'); ax.set_ylabel('Difference in P(correct)')
    return fig


# --------------------------------------------------------------------------- page 11: strategy by session index
def page_strategy_distribution(D):
    k = D.k
    T = {v: D.table(v, 'strategy_distribution_by_session_index') for v in VKEYS}
    fig = plt.figure(figsize=(14, 10))
    header(fig, k, 'strategy distribution across chronologically ordered sessions',
           'Windowed fraction of sessions per cluster by session index (fraction_window from report page 11). '
           'Solid = single-models clusters; dashed = M5 clusters.')
    cluster_legend(fig, k, 0.955)
    gs = fig.add_gridspec(3, 3, left=0.05, right=0.98, top=0.9, bottom=0.05, hspace=0.45, wspace=0.25)
    ax = fig.add_subplot(gs[0, :])
    for v in VKEYS:
        t = T[v][T[v].scope == 'all mice']
        for c in range(1, k + 1):
            s = t[t.cluster_label == c].sort_values('session_index')
            st = style(v, c); st['ms'] = 2
            ax.plot(s.session_index, s.fraction_window, **st)
    ax.set_ylim(0, 1); ax.set_title('All mice'); ax.set_xlabel('Session index'); ax.set_ylabel('Fraction of sessions')
    for i, m in enumerate(MICE):
        ax = fig.add_subplot(gs[1 + i // 3, i % 3])
        for v in VKEYS:
            t = T[v][T[v].subject == m]
            for c in range(1, k + 1):
                s = t[t.cluster_label == c].sort_values('session_index')
                st = style(v, c); st['ms'] = 2
                ax.plot(s.session_index, s.fraction_window, **st)
        ax.set_ylim(0, 1); ax.set_title(m); ax.set_xlabel('Session index'); ax.set_ylabel('Fraction')
    return fig


PAGES = [('01_agreement', page_agreement), ('02_fingerprint', page_fingerprint), ('03_profiles', page_profiles),
         ('04a_heatmap_sorted_by_single', lambda D: page_heatmap(D, 'single')),
         ('04b_heatmap_sorted_by_m5', lambda D: page_heatmap(D, 'm5')),
         ('05_choice_behavior', page_choice), ('06_reaction_time', page_rt_duration),
         ('07_reaction_time_mean', page_rt_mean), ('08_reaction_time_transitions', page_rt_transitions),
         ('09_strategy_over_time', page_strategy_time), ('10_sequence_dynamics', page_sequence),
         ('11_strategy_distribution', page_strategy_distribution)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, default=3)
    a = ap.parse_args()
    D = Data(a.k)
    out = OUT_ROOT/f'K{a.k}'
    out.mkdir(parents=True, exist_ok=True)
    report = out/f'K{a.k}_comparison_report.pdf'
    with PdfPages(report) as pdf:
        for name, fn in PAGES:
            fig = fn(D)
            fig.savefig(out/f'K{a.k}_{name}.pdf')
            pdf.savefig(fig)
            plt.close(fig)
            print('wrote', name)
    # session-level label table for checking
    t = pd.DataFrame({'subject': D.subject, 'single_cluster': D.a, 'm5_cluster': D.b}, index=D.shared)
    t['same'] = t.single_cluster == t.m5_cluster
    t.rename_axis('session_id').to_csv(out/f'K{a.k}_session_labels_both_versions.csv')
    print('report:', report)


if __name__ == '__main__':
    main()
