"""K2-style report for two selected session groups, shown with both feature sets (single models and M5 contrasts).

Group 1 = dynamic sessions, group 2 = matched comparison (see selection.py). Pages are drawn by the shared,
unchanged K-report renderer (post_analysis.cluster_report_pages.render) from two run objects that carry the same
group labels: one with the single-model gains, one with the M5 contrasts (each run's own build(), read-only).
In the figures "Cluster 1" = Dynamic sessions and "Cluster 2" = Matched comparison; other sessions are not shown.

Usage:  python -m post_analysis.dynamic_vs_matched_sessions
"""
from dataclasses import replace
from pathlib import Path
import json
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pypdf import PdfReader, PdfWriter

from post_analysis.cluster_report_pages import render as R
from post_analysis.cluster_report_pages import runs
from post_analysis.chance_gain_l2_kmeans_five_single_6mice import report as single_report
from post_analysis.m5_unit_l2_kmeans_five_features_6mice import report as m5_report
from . import selection

K = 2
OUT = runs.CLUSTERING/'dynamic_vs_matched_sessions_6mice'
COLORS = ['#4477AA', '#EE6677']
FEATS = [('sensory', 'Sensory'), ('action_history_total', 'Action history'), ('wsls_history_total', 'WSLS history'),
         ('dynamic_context_total', 'Dynamic context'), ('internal_bias', 'Internal bias')]


def selection_page(table, bal):
    """Page 2: the selection rule, group composition, balance of both models' gains, the selection criteria."""
    def page(k):
        fig = plt.figure(figsize=(22, 15))
        fig.suptitle('Dynamic sessions vs matched comparison: how the two groups were chosen', x=.03, ha='left',
                     fontsize=20, fontweight='bold', y=.985)
        text = (
            'Cluster 1 = DYNAMIC SESSIONS (n={n1}). All three conditions hold (every cut at zero; no tuned threshold):\n'
            '  1. g_dynamic > g_action: single models fitted alone, dynamic context predicts the held-out session better than\n'
            '     action history (gain over chance, ln 2 - L).  This condition alone removes MC16 (2/66) and MC17 (0/10).\n'
            '  2. M5 dynamic contribution > 0: the full joint M5 model predicts the held-out session better WITH dynamic context\n'
            '     than without it, L(M5 without dynamic) - L(full M5) > 0, i.e. dynamic adds beyond action + WSLS history.\n'
            '  3. Model signature > 0: in the session\'s own fitted M5, the dynamic component predicts switch expectation on\n'
            '     common-common-rare-common sequences: Delta = P_full(correct) - P_noDynamic(correct);\n'
            '     signature = [late - early Delta on the rare trial] - [late - early Delta on the common after it]\n'
            f'     (early = block positions 3-{selection.EARLY_MAX}, late = {selection.LATE_MIN}+; formal block starts, biased blocks, no warm-up).\n\n'
            'Cluster 2 = MATCHED COMPARISON (n={n2}): sessions whose full M5 model finds no dynamic contribution (<= 0),\n'
            '  one per dynamic session, optimal 1:1 matching (Hungarian, Mahalanobis distance) on single-model sensory and\n'
            '  action-history gains, without replacement.\n\n'
            'Exploratory: groups are selected from held-out predictions of the same sessions whose behaviour is shown.'
        ).format(n1=(table.group == 1).sum(), n2=(table.group == 2).sum())
        fig.text(.03, .945, text, va='top', fontsize=12.5, family='monospace')

        ax = fig.add_axes([.04, .06, .28, .5])
        ct = table[table.group > 0].groupby(['group', 'subject']).size().unstack(fill_value=0)
        x = np.arange(ct.shape[1])
        for i, g in enumerate(ct.index):
            ax.bar(x + (i - .5)*.4, ct.loc[g], .4, color=COLORS[i], label=selection.GROUP_NAMES[g])
            for xi, v in zip(x, ct.loc[g]):
                ax.text(xi + (i - .5)*.4, v + .2, str(v), ha='center', fontsize=10)
        ax.set_xticks(x, ct.columns); ax.set_ylabel('Sessions'); ax.set_title('Sessions per mouse', fontweight='bold')
        ax.legend(frameon=False); ax.spines[['top', 'right']].set_visible(False)

        ax = fig.add_axes([.43, .06, .22, .5])
        names = [f'{m}: {lab}' for m in ('single', 'm5') for _, lab in FEATS]
        b = bal.set_index('feature').loc[[f'{m}_{f}' for m in ('single', 'm5') for f, _ in FEATS]]
        y = np.arange(len(b))[::-1]
        ax.barh(y, b.smd, color=['#555555' if 'dynamic' not in n else '#AA3377' for n in b.index])
        ax.axvline(0, color='k', lw=.8)
        for v in (-.1, .1): ax.axvline(v, color='#999999', ls=':', lw=.8)
        ax.set_yticks(y, names, fontsize=10); ax.set_xlabel('Standardized mean difference (dynamic - matched)')
        ax.set_title('Balance of both models\' gains', fontweight='bold'); ax.spines[['top', 'right']].set_visible(False)

        ax = fig.add_axes([.72, .06, .26, .5])
        other = table[table.group == 0]
        ax.scatter(other.single_action_history_total, other.single_dynamic_context_total, s=14, c='#cccccc', label='Not selected')
        for g in (1, 2):
            s = table[table.group == g]
            ax.scatter(s.single_action_history_total, s.single_dynamic_context_total, s=30, c=COLORS[g - 1],
                       label=selection.GROUP_NAMES[g], edgecolor='white', lw=.4)
        lim = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
        ax.plot(lim, lim, color='k', lw=.8, ls='--'); ax.text(lim[1], lim[1], ' dynamic = action', fontsize=9, va='top', ha='right')
        ax.set_xlabel('Single-model action-history gain (nats/trial)'); ax.set_ylabel('Single-model dynamic-context gain (nats/trial)')
        ax.set_title('Condition 1: dynamic vs action (single models)', fontweight='bold')
        ax.legend(frameon=False, fontsize=9); ax.spines[['top', 'right']].set_visible(False)
        return fig
    return page


BINS = [2, 6, 10, 14, 18, 22, 26, 40]
BIN_LABELS = ['3-6', '7-10', '11-14', '15-18', '19-22', '23-26', '27+']


def block_position_page(table, seq):
    """Hypothesis page: rare and common-after-rare accuracy across the whole biased block (no position cap)."""
    s = seq.merge(table[['session_id', 'group', 'subject']], on='session_id')
    s = s[(s.group > 0) & s.trace.isin(['rare', 'post'])].copy()
    s['bin'] = pd.cut(s.position, BINS, labels=BIN_LABELS)
    s['effect'] = s.p_full - s.p_nodyn
    s['resid'] = s.correct - s.p_nodyn
    per = s.groupby(['group', 'trace', 'bin', 'session_id'], observed=True)[['correct', 'p_full', 'p_nodyn', 'effect', 'resid']].mean()
    summ = per.groupby(['group', 'trace', 'bin'], observed=True).agg(['mean', 'sem', 'count'])
    fig, axes = plt.subplots(2, 4, figsize=(26, 13))
    fig.suptitle('Rare and common-after-rare accuracy across the whole block (common-common-rare-common sequences)',
                 x=.03, ha='left', fontsize=20, fontweight='bold', y=.995)
    fig.text(.03, .955, 'Biased blocks, formal block start, no warm-up, no position cap. Each session averaged per bin first; '
             'mean +/- SEM across sessions (n sessions at each point in column 1). Blue = Dynamic sessions (C1), '
             'red = Matched comparison (C2).\nHypothesis (switch expectation): in dynamic sessions the rare trial gets MORE accurate '
             'and the common trial after it LESS accurate later in the block.', fontsize=12, va='top', color='#444444')
    x = np.arange(len(BIN_LABELS))
    titles = ['Observed P(correct)', 'Observed (solid), full M5 (dashed),\nM5 without dynamic (dotted)',
              'Dynamic effect in the model:\nP_full - P_noDynamic', 'Observed minus M5-without-dynamic prediction']
    for r, (tr, name) in enumerate((('rare', 'Rare trial  (C-C-[R]-C)'), ('post', 'Common after rare  (C-C-R-[C])'))):
        for c in range(4):
            ax = axes[r, c]
            for g in (1, 2):
                try:
                    d = summ.loc[(g, tr)].reindex(BIN_LABELS)
                except KeyError:
                    continue
                col = COLORS[g - 1]; off = (g - 1.5)*.08
                if c == 0:
                    ax.errorbar(x + off, d[('correct', 'mean')], d[('correct', 'sem')], color=col, marker='o', lw=2, capsize=3,
                                label=selection.GROUP_NAMES[g])
                    for xi, n in zip(x, d[('correct', 'count')]):
                        if np.isfinite(n):
                            ax.text(xi, .03 + .05*(g - 1), f'n={int(n)}', color=col, fontsize=8, ha='center', va='bottom',
                                    transform=ax.get_xaxis_transform())
                elif c == 1:
                    ax.plot(x + off, d[('correct', 'mean')], color=col, marker='o', lw=2)
                    ax.plot(x + off, d[('p_full', 'mean')], color=col, ls='--', lw=1.8)
                    ax.plot(x + off, d[('p_nodyn', 'mean')], color=col, ls=':', lw=1.8)
                else:
                    key = 'effect' if c == 2 else 'resid'
                    ax.errorbar(x + off, d[(key, 'mean')], d[(key, 'sem')], color=col, marker='o', lw=2, capsize=3)
            if c >= 2:
                ax.axhline(0, color='#888888', lw=.8)
            ax.set_xticks(x, BIN_LABELS); ax.set_xlabel('Position of the rare trial in the block (trial)')
            ax.set_title(titles[c] if r == 0 else '', fontsize=13, fontweight='bold')
            if c == 0:
                ax.set_ylabel(name + '\nP(correct)', fontsize=13)
                if r == 0: ax.legend(frameon=False, fontsize=11)
            ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, .91))
    table_out = summ.copy()
    table_out.columns = ['_'.join(c) for c in table_out.columns]
    return fig, table_out.reset_index()


def _run(build, table, lab, which, dest, page2):
    base = build()
    assert list(base.raw.session_id.astype(str)) == list(table.session_id.astype(str)), 'row order differs'
    feat = 'five single-model gains over chance' if which == 'single' else 'five M5 model contrasts'
    p3 = dict(base.page3, title='Gains of the two session groups (' + ('single models' if which == 'single' else 'M5 contrasts') + ')',
              subtitle='Cluster 1 = Dynamic sessions, Cluster 2 = Matched comparison. Each point is one held-out session; '
                       'dark bars show group medians.')
    p4 = dict(base.page4, title='Dynamic sessions (C1) vs matched comparison (C2): session heatmaps, ' + feat,
              subtitle='{n} selected held-out sessions  |  ' + feat + '  |  groups from the dynamic-session selection rule')
    # heatmap rows: dynamic sessions by model signature (strongest first); each matched session in its partner's row
    sid = table.session_id.astype(str).tolist()
    g1 = table[table.group == 1].sort_values('model_signature', ascending=False)
    rows1 = [sid.index(s) for s in g1.session_id.astype(str)]
    rows2 = [sid.index(p) for p in g1.matched_partner.astype(str)]
    order = np.array(rows1 + rows2)
    p4['caption'] = ('One row per session; identical row order across panels. White line separates the groups.\n'
                     'Dynamic sessions are ordered by model signature (strongest first); each matched session sits in the '
                     'same row position as its dynamic partner.')
    return replace(base, key=f'dynamic_vs_matched_{which}', method=f'Dynamic vs matched sessions ({feat})',
                   labels={K: lab}, ks=(K,), report_dirs=lambda k: [dest], tables_dir=dest/'tables',
                   page2=page2, page3=p3, page4=p4, order=lambda l, k: order)


def build(out=OUT):
    out = Path(out)
    sel_dir = out/'01_selection'
    sel_dir.mkdir(parents=True, exist_ok=True)
    table, lab, seq = selection.select()
    bal = selection.balance(table)
    table.to_csv(sel_dir/'session_groups.csv', index=False)
    bal.to_csv(sel_dir/'balance_both_models.csv', index=False)
    seq.to_csv(sel_dir/'ccrc_sequences_model_signature.csv', index=False)
    (sel_dir/'rule.json').write_text(json.dumps(dict(
        group1='Dynamic sessions: g_dynamic > g_action (single models) AND m5 dynamic contribution > 0 AND M5 dynamic signature > 0',
        group2='Matched comparison: m5 dynamic contribution <= 0; optimal 1:1 Mahalanobis matching on single sensory + action gains',
        early_positions=f'3-{selection.EARLY_MAX}', late_positions=f'{selection.LATE_MIN}+',
        n=dict(dynamic=int((lab == 1).sum()), matched=int((lab == 2).sum()))), indent=2) + '\n')
    page2 = selection_page(table, bal)
    rendered = {}
    for which, build_fn in (('single', single_report.build), ('m5', m5_report.build)):
        dest = out/f'pages_{which}_model_features'
        run = _run(build_fn, table, lab, which, dest, page2)
        tables, methods = R.render(run, K, dest)
        R.write_tables(tables, methods, K, dest/'tables')
        rendered[which] = dest
        print('rendered', which)
    # combined report: feature pages as single/M5 pairs, behaviour pages once
    s, m = rendered['single'], rendered['m5']
    order = [s/'K2_2_methods.pdf', s/'K2_1_fingerprint.pdf', m/'K2_1_fingerprint.pdf',
             s/'K2_3_gains_raw_units.pdf', m/'K2_3_gains_raw_units.pdf',
             s/'K2_4_session_heatmap.pdf', m/'K2_4_session_heatmap.pdf',
             s/'K2_5_choice_behavior.pdf', s/'K2_6_reaction_time.pdf', s/'K2_7_reaction_time_mean_sem.pdf',
             s/'K2_8_reaction_time_transitions.pdf', s/'K2_9_strategy.pdf', m/'K2_9_strategy.pdf',
             s/'K2_10_sequence_dynamics.pdf', s/'K2_11_strategy.pdf']
    fig, pos_table = block_position_page(table, seq)
    fig.savefig(out/'K2_block_position_hypothesis.pdf'); plt.close(fig)
    pos_table.to_csv(sel_dir/'block_position_summary.csv', index=False)
    order.insert(order.index(s/'K2_10_sequence_dynamics.pdf') + 1, out/'K2_block_position_hypothesis.pdf')
    writer = PdfWriter()
    for p in order:
        writer.add_page(PdfReader(p).pages[0])
    with (out/'K2_report.pdf').open('wb') as f:
        writer.write(f)
    (out/'README.md').write_text(textwrap.dedent(f'''\
        # Dynamic sessions vs matched comparison (6 mice, held-out sessions)

        Cluster 1 in every figure = Dynamic sessions (n={(lab == 1).sum()}); Cluster 2 = Matched comparison (n={(lab == 2).sum()}).
        Selection rule and balance: 01_selection/ and page 1 of K2_report.pdf. Built by
        post_analysis/dynamic_vs_matched_sessions (no refits; existing renderer and run builders used unchanged).

        K2_report.pdf page order: 1 selection rule; 2-3 fingerprint (single models, M5); 4-5 gains (single, M5);
        6-7 session heatmaps (single, M5; both include all 22 Figure-25 model NLLs); 8 choice behavior; 9 RT vs duration;
        10 mean RT; 11 RT around transitions; 12-13 strategy over time (single, M5 features); 14 sequence dynamics;
        15 whole-block hypothesis page (rare / common-after-rare by block position, observed vs M5 with and without dynamic);
        16 strategy distribution by session index.
        pages_single_model_features/ and pages_m5_features/ hold every page of each run separately (behaviour pages are
        identical in both, because the sessions and groups are the same).
        '''))
    print('report:', out/'K2_report.pdf')


if __name__ == '__main__':
    build()
