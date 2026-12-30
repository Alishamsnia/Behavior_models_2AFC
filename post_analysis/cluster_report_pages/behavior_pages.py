"""Report pages 5-8 for any K: choice behaviour, RT by duration (square panels),
RT means and transition-aligned RT.

This is the K5 reference implementation (post_analysis/m5_unit_l2_kmeans/k5_figures.py)
with K as an argument; the statistics are unchanged. Page 6 is laid out in inches so
every plotting panel is square and each significance table is sized to its number
of cluster pairs.
"""
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from post_analysis.zero_anchored_ward import behavior as bh

COLORS = ['#4477AA', '#EE6677', '#228833', '#AA3377', '#CCBB44', '#66CCEE', '#EE7733', '#777777']
KEYS = ['subject', 'session_id']
RT_ROWS = (
    ('Block', ('All trials', 'Neutral block', 'Short block', 'Long block')),
    ('Stimulus expectation and outcome', ('Common trials', 'Rare trials', 'Reward - biased', 'Punish - biased')),
    ('Block x outcome', ('Short - reward', 'Short - punish', 'Long - reward', 'Long - punish')),
    ('Expectation x outcome', ('Common - reward', 'Common - punish', 'Rare - reward', 'Rare - punish')),
)
MEAN_CONDITIONS = (*RT_ROWS[0][1], *RT_ROWS[1][1], *RT_ROWS[3][1], *RT_ROWS[2][1])
TITLES = {'Common trials': 'Common stimulus', 'Rare trials': 'Rare stimulus',
          'Reward - biased': 'Reward (biased blocks)', 'Punish - biased': 'Punish (biased blocks)'}
NUMBER = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight', 10: 'ten'}
TITLES_PAGE = ['choice_behavior', 'reaction_time_shared_bins_with_statistics',
               'reaction_time_mean_sem_with_statistics', 'reaction_time_transitions']


def pairs(k):
    return tuple(combinations(range(1, k+1), 2))


def words(n):
    return NUMBER.get(n, str(n))


def holm_adjust(frame):
    frame = frame.copy()
    frame['p_holm'] = np.nan
    valid = frame.loc[np.isfinite(frame.p_raw), 'p_raw'].sort_values(kind='stable')
    m = len(valid)
    if m:
        frame.loc[valid.index, 'p_holm'] = np.minimum(1., np.maximum.accumulate(valid.to_numpy()*(m-np.arange(m))))
    return frame


def welch_pairs(frame, k, **metadata):
    rows = []
    for a, b in pairs(k):
        x = frame.loc[frame.cluster_label.eq(a), 'latency_s'].dropna().to_numpy(float)
        y = frame.loc[frame.cluster_label.eq(b), 'latency_s'].dropna().to_numpy(float)
        result = ttest_ind(x, y, equal_var=False) if min(len(x), len(y)) >= 2 else None
        rows.append(dict(**metadata, cluster_a=a, cluster_b=b, n_a=len(x), n_b=len(y),
                         delta_s=float(x.mean()-y.mean()) if len(x) and len(y) else np.nan,
                         t=float(result.statistic) if result is not None else np.nan,
                         df=float(getattr(result, 'df', np.nan)) if result is not None else np.nan,
                         p_raw=float(result.pvalue) if result is not None else np.nan))
    return rows


def rt_statistics(tagged, k):
    eligible = tagged[tagged.latency_eligible].copy()
    summary, tests, duration, bin_tests = [], [], [], []
    masks = bh.rt_masks(eligible)
    for condition in MEAN_CONDITIONS:
        frame = eligible[masks[condition]]
        for c in range(1, k+1):
            x = frame[frame.cluster_label.eq(c)]
            summary.append(dict(condition=condition, cluster_label=c, mean=x.latency_s.mean(),
                                sd=x.latency_s.std(ddof=1), sem=x.latency_s.sem(ddof=1),
                                n_trials=len(x), n_sessions=len(x[KEYS].drop_duplicates()), n_mice=x.subject.nunique()))
        tests.extend(welch_pairs(frame, k, condition=condition))
        # Shared boundaries from all clusters before slicing; identical durations stay together.
        binned = bh.duration_bins(frame, shared_edges=True)
        for bin_number, group in binned.groupby('duration_bin', sort=True):
            metadata = dict(condition=condition, category_long=int(bin_number)//4, isi_bin=int(bin_number) % 4,
                            duration_min=group.duration_s.min(), duration_max=group.duration_s.max())
            bin_tests.extend(welch_pairs(group, k, **metadata))
            for c in range(1, k+1):
                x = group[group.cluster_label.eq(c)]
                if x.empty:
                    continue
                duration.append(dict(**metadata, cluster_label=c, isi_mean=x.duration_s.mean(),
                                     latency_mean=x.latency_s.mean(), latency_sem=x.latency_s.sem(ddof=1),
                                     n_trials=len(x), n_sessions=len(x[KEYS].drop_duplicates())))
    return pd.DataFrame(summary), holm_adjust(pd.DataFrame(tests)), pd.DataFrame(duration), holm_adjust(pd.DataFrame(bin_tests))


def significance(value):
    if not np.isfinite(value):
        return 'NA'
    return '***' if value < .001 else '**' if value < .01 else '*' if value < .05 else 'ns'


def axis_style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=9)
    ax.grid(False)


def psych_panel(ax, frame, title, records, k, cluster=None):
    if cluster is None:
        traces = [(c, frame[frame.cluster_label.eq(c)], '-', COLORS[c-1],
                   f'Cluster {c} ({len(frame[frame.cluster_label.eq(c)][KEYS].drop_duplicates())} sessions, '
                   f'{int(frame.cluster_label.eq(c).sum())} trials)', COLORS[c-1]) for c in range(1, k+1)]
    else:
        traces = [(cluster, frame[frame.true_block.eq(block)], line, COLORS[cluster-1],
                   f'{label} ({int(frame.true_block.eq(block).sum())} trials)', face)
                  for block, label, line, face in [('S', 'Short block', '--', 'white'),
                                                 ('L', 'Long block', '-', COLORS[cluster-1])]]
    for c, trials, line, color, label, face in traces:
        if trials.empty:
            continue
        stats = bh.binned(trials, 'choice_long')
        ax.errorbar(stats.duration_s, stats['mean'], yerr=stats['sem'], fmt='o', color=color, mfc=face,
                    ms=4.5, capsize=2, lw=1.1, label=label)
        params = bh.psychometric(trials)
        if params is not None:
            x = np.linspace(.15, 2.35, 200)
            ax.plot(x, bh.curve(x, *params), color=color, lw=1.8, ls=line)
        records.append(stats.assign(K=k, cluster_label=c, panel=title, trace=label))
    ax.axhline(.5, color='.6', ls='--', lw=.8)
    ax.axvline(1.25, color='.6', ls=':', lw=.8)
    ax.set_ylim(-.03, 1.03)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel('Stimulus duration (s)')
    ax.set_ylabel('P(choose long)')
    ax.legend(frameon=False, fontsize=7.5, loc='upper left')
    axis_style(ax)


def event_panel(ax, events, title, k, value='correct', transition=True, show_legend=True):
    summaries = []
    xx = np.arange(-20, 20) if transition else np.arange(-2, 3)
    for c in range(1, k+1):
        original = events[events.cluster_label.eq(c)].dropna(subset=[value])
        g = bh.bridge_events(original, value) if transition else original
        if g.empty:
            continue
        stats = g.groupby('rel')[value].agg(['mean', 'sem', 'size']).reindex(xx)
        label = f'Cluster {c} ({len(original[KEYS].drop_duplicates())} sessions, {original.event_id.nunique()} events)'
        color = COLORS[c-1]
        ax.plot(xx, stats['mean'], '-o', color=color, lw=1.5, ms=2.5, label=label)
        ax.fill_between(xx, stats['mean']-stats['sem'], stats['mean']+stats['sem'], color=color, alpha=.15, lw=0)
        if transition and g.bridge.any() and np.isfinite(stats.loc[-1, 'mean']):
            ax.scatter(-1, stats.loc[-1, 'mean'], s=30, facecolors='white', edgecolors=color, linewidths=1.3, zorder=5)
        summaries.append(stats.reset_index(names='rel').assign(K=k, cluster_label=c, panel=title))
    ax.axvline(0, color='black', ls='--', lw=.9)
    if transition:
        ax.axvspan(0, 19.5, color='gray', alpha=.08, lw=0)
        ax.set_xlim(-20.5, 19.5)
    else:
        ax.set_xticks([-2, -1, 0, 1, 2], ['-2', '-1', 'rare', '+1', '+2'])
    ax.set_title(title, fontsize=11)
    ax.set_ylabel('P(correct)' if value == 'correct' else 'Reaction time (s)')
    ax.set_xlabel('Trial relative to adjusted block transition' if transition else 'Trial relative to rare trial')
    if show_legend and ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=7.2, loc='lower left')
    axis_style(ax)
    return summaries


def choice_page(tagged, transitions, rare_events, k, method, cohort='the four M5 mice'):
    """Page 5: 4 pooled psychometrics (all / neutral / short / long block) + K within-cluster
    + 4 block-transition + 2 rare-trial panels."""
    height = 23.45
    fig = plt.figure(figsize=(20, height))
    panel_height, top, gap = 3.2, 1.85, 1.1

    def axis(row, left, width):
        bottom = height-top-panel_height-row*(panel_height+gap)
        return fig.add_axes([left, bottom/height, width, panel_height/height])
    valid = tagged[tagged.choice_eligible]
    records = []
    for left, (title, frame) in zip(np.linspace(.065, .805, 4), [('All blocks', valid),
            ('Neutral block', valid[valid.true_block.eq('N')]),
            ('Short block', valid[valid.true_block.eq('S')]), ('Long block', valid[valid.true_block.eq('L')])]):
        psych_panel(axis(0, left, .16), frame, title, records, k)
    within = np.linspace(.065, .805, max(k, 2)) if k > 2 else [.148, .63]
    for c, left in zip(range(1, k+1), within):
        psych_panel(axis(1, left, .13 if k > 2 else .264), valid[valid.cluster_label.eq(c)],
                    f'Cluster {c}: short vs long block', records, k, cluster=c)
    for row, kind in [(2, 'S2L'), (3, 'L2S')]:
        for cat, left in [(0, .148), (1, .63)]:
            title = ('Short to Long' if kind == 'S2L' else 'Long to Short') + (' - short trials' if cat == 0 else ' - long trials')
            selected = transitions[transitions.kind.eq(kind) & transitions.category_long.eq(cat)]
            records.extend(event_panel(axis(row, left, .264), selected, title, k))
    for kind, left, title in [('rare_long', .283, 'Rare long trial (in short block)'),
                              ('rare_short', .604, 'Rare short trial (in long block)')]:
        records.extend(event_panel(axis(4, left, .16), rare_events[rare_events.kind.eq(kind)], title, k, transition=False))
    labels = tagged[KEYS+['cluster_label']].drop_duplicates()
    counts = labels.cluster_label.value_counts()
    fig.suptitle(f'Choice Behavior | {method} | K={k}', fontsize=16, weight='bold', y=.985)
    fig.text(.5, .962, 'Psychometrics - block transitions - rare trials     |     ' + '   '.join(
        f'Cluster {c}: {counts.get(c, 0)} sessions' for c in range(1, k+1)), ha='center', fontsize=11)
    mice = set(labels.subject)
    partial = [f'C{c}: '+', '.join(sorted(set(group.subject))) for c, group in labels.groupby('cluster_label') if set(group.subject) != mice]
    if partial:
        fig.text(.5, .945, 'Mouse support: ' + '; '.join(partial) + '. Group means reflect the available mice.', ha='center', fontsize=10, color='#a32626')
    fig.text(.06, .025, f'Observed held-out test-session choices, pooled across {cohort}. Error bars/bands: trial/event SEM. '
             'Open transition markers copy the previous eligible matching-category trial. Exploratory partitions; cluster numbers are local to K.', fontsize=9, color='.3')
    return fig, pd.concat(records, ignore_index=True)


def duration_page(summary, tests, k):
    """Page 6: 4 x 4 grid of square RT-by-duration panels, each over its binwise Holm table."""
    pair_list = pairs(k)
    side, hgap, left, right = 4.7, 1.25, 1.0, .45           # inches
    table_h = .26*(len(pair_list)+1)
    head, title_gap, xlabel_gap, row_gap = 2.3, .75, .75, .55
    block = title_gap+side+xlabel_gap+table_h+row_gap
    width = left+4*side+3*hgap+right
    height = head+4*block+1.3
    fig = plt.figure(figsize=(width, height))
    for row, (heading, conditions) in enumerate(RT_ROWS):
        top = height-head-row*block
        fig.text(left/width, (top-.05)/height, heading, fontsize=14, weight='bold', va='top')
        for col, condition in enumerate(conditions):
            x0 = left+col*(side+hgap)
            y0 = top-title_gap-side
            ax = fig.add_axes([x0/width, y0/height, side/width, side/height])
            g = summary[summary.condition.eq(condition)]
            for c in range(1, k+1):
                h = g[g.cluster_label.eq(c)].sort_values(['category_long', 'isi_bin'])
                ax.errorbar(h.isi_mean, h.latency_mean, yerr=h.latency_sem, fmt='-o', ms=4,
                            color=COLORS[c-1], lw=1.5, capsize=2)
            ax.axvline(1.25, color='.6', ls=':', lw=1)
            ax.set(title=TITLES.get(condition, condition.replace(' - ', ' / ')), ylabel='Reaction time (s)',
                   xlabel='Stimulus duration (s)', xlim=(.1, 2.4))
            axis_style(ax)
            bins = g[['category_long', 'isi_bin']].drop_duplicates().sort_values(['category_long', 'isi_bin'])
            headers = [('S' if r.category_long == 0 else 'L')+str(r.isi_bin+1) for r in bins.itertuples()]
            cells = []
            for a, b in pair_list:
                group_tests = tests[tests.condition.eq(condition) & tests.cluster_a.eq(a) & tests.cluster_b.eq(b)]
                values = []
                for r in bins.itertuples():
                    match = group_tests[group_tests.category_long.eq(r.category_long) & group_tests.isi_bin.eq(r.isi_bin)]
                    values.append(significance(float(match.p_holm.iloc[0])) if len(match) else 'NA')
                cells.append(values)
            if headers:
                tax = fig.add_axes([x0/width, (y0-xlabel_gap-table_h)/height, side/width, table_h/height])
                tax.axis('off')
                table = tax.table(cellText=cells, rowLabels=[f'C{a}-C{b}' for a, b in pair_list], colLabels=headers,
                                  cellLoc='center', bbox=[0, 0, 1, 1])
                table.auto_set_font_size(False)
                table.set_fontsize(7.5)
                for cell in table.get_celld().values():
                    cell.set_linewidth(.3)
                    cell.set_edgecolor('.8')
    fig.text(left/width, (height-.45)/height, f'K={k}: reaction time by stimulus duration - pooled trials',
             fontsize=22, weight='bold', va='top')
    fig.text(left/width, (height-1.1)/height, 'Mean +/- SEM across individual trials; shared duration bins across clusters '
             'within each condition. No mouse/session adjustment.', fontsize=12, va='top')
    fig.legend(handles=[plt.Line2D([], [], color=COLORS[c-1], marker='o', label=f'Cluster {c}') for c in range(1, k+1)],
               loc='upper right', bbox_to_anchor=(1-right/width, (height-.45)/height), ncol=k, frameon=False, fontsize=12)
    n = int(tests.p_holm.notna().sum())
    fig.text(left/width, .35/height, f'Tables: two-sided Welch tests for all {words(len(pair_list))} cluster pair{"s" if len(pair_list) > 1 else ""} '
             f'in each duration bin; Holm correction across {n} estimable binwise tests on this page.\n'
             'S1-S4 / L1-L4 = short/long stimulus quartile bins; identical durations stay together. *** p<.001; ** p<.01; * p<.05; ns p>=.05 (adjusted).\n'
             'Trials treated as independent observations; repeated measures are not modeled. Original RT exclusions retained; no latency trimming.',
             fontsize=11, color='.3', va='bottom')
    return fig


def mean_page(summary, tests, k, error='sem'):
    """Page 7: 16-condition means, sample counts and Holm p values for every cluster pair."""
    pair_list = pairs(k)
    fig, axes = plt.subplots(4, 4, figsize=(24, 25))
    fig.subplots_adjust(left=.06, right=.98, top=.88, bottom=.11, hspace=1.35, wspace=.35)
    for ax, condition in zip(axes.flat, MEAN_CONDITIONS):
        g = summary[summary.condition.eq(condition)].set_index('cluster_label').reindex(range(1, k+1))
        for c in range(1, k+1):
            if pd.notna(g.loc[c, 'mean']):
                ax.errorbar(c, g.loc[c, 'mean'], yerr=g.loc[c, error], fmt='o', color=COLORS[c-1], capsize=6, lw=2)
                ax.annotate(f'n={int(g.loc[c, "n_trials"])}', (c, g.loc[c, 'mean']), xytext=(6, 0), textcoords='offset points', fontsize=7)
        ax.set_xticks(range(1, k+1), [f'C{c}' for c in range(1, k+1)])
        ax.set_xlim(.5, k+.8)
        ax.set_ylabel('Reaction time (s)')
        ax.set_title(condition.replace(' - ', ' / '), fontsize=12)
        ax.margins(y=.20)
        t = tests[tests.condition.eq(condition)].set_index(['cluster_a', 'cluster_b'])
        lines = ['   '.join(f'{a}-{b}: {t.loc[(a, b), "p_holm"]:.2g}' for a, b in pair_list[i:i+3])
                 for i in range(0, len(pair_list), 3)]
        ax.text(.5, -.27, 'Holm p\n'+'\n'.join(lines), transform=ax.transAxes, ha='center', va='top', fontsize=7.5, linespacing=1.5)
        axis_style(ax)
    fig.suptitle(f'K={k}: mean reaction time +/- {error.upper()} - pooled trials', x=.06, ha='left', y=.97, fontsize=21, weight='bold')
    fig.text(.06, .925, f'Points = pooled trial mean; whiskers = +/-1 {error.upper()} across individual trials; n = trials. '
             'Each condition pools its stimulus durations.', fontsize=12)
    n = int(tests.p_holm.notna().sum())
    fig.text(.06, .035, f'Pairwise two-sided Welch t-tests allow unequal sample sizes and variances. Holm correction across all {n} estimable tests on this page.\n'
             'All eligible trials are pooled within each condition and cluster; no mouse stratification or session averaging.\n'
             'Trials are treated as independent; repeated measures are not modeled. SEM = sample SD / square root of trial count.', fontsize=10, color='.3')
    return fig


def transition_page(events, k):
    """Page 8: outcome rows x transition/category columns, all clusters overlaid."""
    fig, axes = plt.subplots(3, 4, figsize=(24, 16), sharex=True)
    fig.subplots_adjust(left=.055, right=.985, top=.88, bottom=.10, hspace=.42, wspace=.18)
    records = []
    for row, outcome in enumerate(['All outcomes', 'Reward', 'Punish']):
        for col, (kind, category) in enumerate([('S2L', 0), ('S2L', 1), ('L2S', 0), ('L2S', 1)]):
            selected = events[events.kind.eq(kind) & events.category_long.eq(category)]
            if outcome != 'All outcomes':
                selected = selected[selected.outcome.eq(outcome)]
            title = ('Short to Long' if kind == 'S2L' else 'Long to Short') + (' - short trials' if category == 0 else ' - long trials') + '\n'+outcome
            stats = event_panel(axes[row, col], selected, title, k, value='latency_s', show_legend=False)
            records.extend([s.assign(kind=kind, category_long=category, outcome=outcome) for s in stats])
            counts = [selected[selected.cluster_label.eq(c) & selected.rt_valid].event_id.nunique() for c in range(1, k+1)]
            axes[row, col].text(.02, .97, 'Events ' + ' / '.join(f'C{c}' for c in range(1, k+1))+': '+' / '.join(map(str, counts)),
                                transform=axes[row, col].transAxes, va='top', fontsize=8)
            axes[row, col].margins(y=.12)
    fig.legend(handles=[plt.Line2D([], [], color=COLORS[c-1], label=f'Cluster {c}') for c in range(1, k+1)],
               loc='upper right', bbox_to_anchor=(.985, .955), ncol=k, frameon=False)
    fig.suptitle(f'K={k}: reaction time aligned to block transitions', x=.055, ha='left', fontsize=22, weight='bold', y=.975)
    fig.text(.055, .925, f'Same adjusted transitions and stimulus-category panels as page 5. Rows split by current-trial outcome; '
             f'all {words(k)} clusters are overlaid.', fontsize=12)
    fig.text(.055, .035, 'Mean +/- trial/event SEM; automatic y limits separately for each panel. Repeated/overlapping events are descriptive.\n'
             'Warm-up, negative-lick and invalid latency trials excluded; no trimming. Open markers at -1 copy the previous eligible matching trial when -1 is absent.', fontsize=11, color='.3')
    return fig, pd.concat(records, ignore_index=True)


def statistics_tables(tagged, transitions, k):
    """The machine-readable RT tables written next to every report (K{k}_rt_*.csv)."""
    summary, tests, duration, bin_tests = rt_statistics(tagged, k)
    return dict(condition_summary=summary, pairwise_tests=tests, duration_binned_extended=duration,
                binwise_pairwise_tests=bin_tests, transition_events=transitions)


def methods_record(k, method, tests, bin_tests):
    return dict(
        K=k, cluster_pairs=[list(p) for p in pairs(k)],
        page_6='Pooled-trial RT mean and SEM at shared duration bins (square panels), with binwise Holm significance tables',
        page_7=f'Pooled-trial RT mean and SEM by condition; all {words(len(pairs(k)))} cluster pairs with Holm p values',
        page_8='Transition-aligned RT mean and event SEM, split by current outcome',
        tests='Two-sided Welch t-tests across individual eligible trial RTs; no subject/session adjustment',
        correction=dict(condition_level_tests=int(tests.p_holm.notna().sum()),
                        binwise_tests=int(bin_tests.p_holm.notna().sum()), families='Separate condition-level and binwise Holm families'),
        bins='Shared pooled-duration quartile edges within condition and stimulus category; identical durations stay together',
        assumptions='Trials treated as independent; repeated measures are not modeled; exploratory descriptive comparisons',
        clustering=f'Existing {method} K{k} labels; no refitting or reclustering')
