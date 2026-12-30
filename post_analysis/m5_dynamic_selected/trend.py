"""Cross-tier summary: do block-age and block-transition measures change as selection gets stricter?"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from post_analysis.m5_raw_kmeans import plots
from . import selection, naming

ORDER = selection.VARIANT_IDS
GROUP_NAMES = selection.GROUPS
OFFSET = {1: -.18, 2: 0., 3: .18}
SESSION_METRICS = [('block_context_shift', 'Block context shift\nP(long | long block) - P(long | short block)'),
                   ('adjusted_rapid_S2L_recovery', 'Adjusted rapid S->L recovery'),
                   ('adjusted_rapid_L2S_recovery', 'Adjusted rapid L->S recovery'),
                   ('rare_accuracy_cost', 'Rare-trial accuracy cost\n(common - rare accuracy)'),
                   ('balanced_accuracy', 'Balanced accuracy'),
                   ('test_sensory_gain', 'Test sensory gain (nats/trial)')]
SEQUENCE_METRICS = [('E_gap', 'E: punished - rewarded gap'), ('F_post_minus_pre', 'F: post-rare - pre-rare common')]


def _x(ax):
    ax.set_xticks(range(len(ORDER)), [naming.TICKS[v] for v in ORDER], rotation=30, ha='right'); ax.axvline(3.5, color='.85', lw=1); ax.axvline(6.5, color='.85', lw=1)
    ax.axhline(0, color='.75', lw=.7, ls=':')


def equal_mouse_mean(frame, column, rng, reps=2000):
    """Mean of mouse means; 95% interval from resampling sessions within each mouse."""
    groups = [g[column].dropna().to_numpy() for _, g in frame.groupby('subject')]
    groups = [g for g in groups if len(g)]
    if not groups:
        return np.nan, np.nan, np.nan, 0, 0
    point = np.mean([g.mean() for g in groups])
    boot = np.array([np.mean([rng.choice(g, len(g)).mean() for g in groups]) for _ in range(reps)])
    return point, np.quantile(boot, .025), np.quantile(boot, .975), sum(len(g) for g in groups), len(groups)


def session_summary(table, observed):
    rng = np.random.default_rng(selection.SEED)
    t = table.merge(observed, on=['subject', 'session_id'], validate='one_to_one')
    rows = []
    for vid in ORDER:
        for subset, mask in (('all', np.ones(len(t), bool)), ('converged_both', t.converged_both.to_numpy())):
            for g in GROUP_NAMES:
                f = t[mask & t[f'group_{vid}'].eq(g).to_numpy()]
                for metric, _ in SESSION_METRICS:
                    p, lo, hi, n, m = equal_mouse_mean(f, metric, rng)
                    rows.append(dict(variant=vid, subset=subset, group=GROUP_NAMES[g], cluster_label=g, metric=metric,
                                     mean=p, lo=lo, hi=hi, n_sessions=n, n_mice=m))
    return pd.DataFrame(rows)


def collect_block_age(out):
    frames, seq = [], []
    for vid in ORDER:
        tables = out / vid / '10_block_age_and_sequences/tables'
        frames.append(pd.read_csv(tables / 'block_age_three_phase.csv').assign(variant=vid))
        s = pd.read_csv(tables / 'sequence_session_metrics.csv')
        for (ctx, g), x in s.groupby(['context', 'cluster_label']):
            for metric, _ in SEQUENCE_METRICS:
                v = x[metric].dropna()
                seq.append(dict(variant=vid, context=ctx, cluster_label=g, metric=metric, mean=v.mean(),
                                sem=v.sem() if len(v) > 1 else np.nan, n_sessions=len(v)))
    return pd.concat(frames, ignore_index=True), pd.DataFrame(seq)


def _points(ax, frame, value, lo=None, hi=None):
    for g in GROUP_NAMES:
        f = frame[frame.cluster_label.eq(g)].set_index('variant').reindex(ORDER)
        x = np.arange(len(ORDER)) + OFFSET[g]
        y = f[value].to_numpy(float)
        if lo is not None:  # percentile intervals need not contain the point estimate
            ax.vlines(x, f[lo].to_numpy(float), f[hi].to_numpy(float), color=plots.COLORS[g - 1], alpha=.6, lw=1)
        ax.plot(x[:4], y[:4], '-', color=plots.COLORS[g - 1], lw=1); ax.plot(x[4:7], y[4:7], '-', color=plots.COLORS[g - 1], lw=1)
        ax.scatter(x, y, color=plots.COLORS[g - 1], s=28, zorder=3, label=GROUP_NAMES[g])
    _x(ax)


def run(out, table, observed):
    dest = out / '00_tier_trend'; dest.mkdir(parents=True)
    sess = session_summary(table, observed); sess.to_csv(dest / 'session_metrics_by_variant_and_group.csv', index=False)
    three, seq = collect_block_age(out)
    three.to_csv(dest / 'block_age_three_phase_by_variant.csv', index=False); seq.to_csv(dest / 'sequence_metrics_by_variant.csv', index=False)
    note = ('x: variants lenient -> strict (held-out test gain thresholds, then held-out test dynamic/sensory ratios) and the retained exploratory duplicate of the 0.005 test-gain rule. '
            'D = selected, A0 = active dynamic not selected, I = inactive dynamic.')
    with PdfPages(dest / 'tier_trend.pdf') as pdf:
        fig, axes = plots.shell('Block age: last 5 trials minus reference (trials 9-15), by variant', 2, 3, size=(20, 11), note=note)
        three = three.rename(columns={'cluster': 'cluster_label'})
        for i, condition in enumerate(('common', 'rare')):
            for j, context in enumerate(('All', 'Short', 'Long')):
                ax = axes[i, j]
                f = three[three.condition.eq(condition) & three.context.eq(context)].copy()
                for c in ('contrast', 'contrast_lo', 'contrast_hi'): f[c] = 100 * f[c]
                _points(ax, f, 'contrast', 'contrast_lo', 'contrast_hi')
                ax.set_title(f'{context} biased blocks | {condition} trials')
                ax.set_ylabel('Change in ' + ('error rate' if condition == 'common' else 'accuracy') + ' (percentage points)')
        axes[0, 0].legend(fontsize=9)
        plots.footer(fig, 'Adjusted block-end contrasts from each variant\'s block-age report (session/block bootstrap 95% intervals, as in that report).\n'
                          'Common: change in error rate; rare: change in accuracy. Strict tiers have few sessions; intervals widen accordingly.')
        pdf.savefig(fig, facecolor='white'); plt.close(fig)

        for subset in ('all', 'converged_both'):
            fig, axes = plots.shell(f'Block-transition and session measures by variant ({"all sessions" if subset == "all" else "both A and B converged"})',
                                    2, 3, size=(20, 11), note=note)
            for ax, (metric, label) in zip(axes.flat, SESSION_METRICS):
                f = sess[sess.subset.eq(subset) & sess.metric.eq(metric)]
                _points(ax, f, 'mean', 'lo', 'hi'); ax.set_title(label)
            axes[0, 0].legend(fontsize=9)
            plots.footer(fig, 'Equal-mouse means of session values; 95% intervals resample sessions within mouse (2,000 draws). '
                              'Sessions in overlapping sliding windows are dependent.\nSensory strength is shown because ratio tiers favor weaker-sensory sessions.')
            pdf.savefig(fig, facecolor='white'); plt.close(fig)

        fig, axes = plots.shell('Sequence dynamics by variant (session means +/- SEM)', 2, 3, size=(20, 11), note=note)
        for i, (metric, label) in enumerate(SEQUENCE_METRICS):
            for j, context in enumerate(('All', 'Short', 'Long')):
                f = seq[seq.metric.eq(metric) & seq.context.eq(context)].copy()
                f['lo'] = f['mean'] - f['sem']; f['hi'] = f['mean'] + f['sem']
                _points(axes[i, j], f, 'mean', 'lo', 'hi'); axes[i, j].set_title(f'{label} | {context} biased blocks')
        axes[0, 0].legend(fontsize=9)
        pdf.savefig(fig, facecolor='white'); plt.close(fig)
    (dest / 'README.md').write_text(
        '# Held-out test-session threshold comparisons\n\n'
        'All rules use the held-out test session of each sliding window. Selected sessions satisfy the activity '
        'requirement and gain or ratio threshold; Active, unselected sessions have an active dynamic component '
        'but do not satisfy the rule; Inactive sessions have dynamic weight <= 0.001.\n\n'
        '- Page 1: block-end contrasts, last five trials versus trials 9-15.\n'
        '- Pages 2-3: transition and session measures, for all sessions and for converged full/no-dynamic fits.\n'
        '- Page 4: common- and rare-stimulus sequence summaries.\n\n'
        'Gain thresholds are 0, 0.001, 0.002 and 0.005 nats/trial; ratios are 1%, 2% and 5%, '
        'with positive dynamic gain and a sensory denominator floor of 0.001 nats/trial. '
        'All comparisons are descriptive because the same test sessions define and describe the groups. '
        'The retained exploratory 0.005 folder duplicates the main 0.005 test-gain rule.\n')
