"""Rule-based M5 strategy taxonomy: session-local tests, fixed labels, behavioral report (PDF only).

Run from the repository root: python -B -m post_analysis.m5_strategy_taxonomy
Inputs: the saved M5 fits and raw behaviour files only.
No model is refitted.
"""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import expit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pypdf import PdfReader
from threadpoolctl import threadpool_limits

from . import core, data, behavior
from . import taxonomy as T
from . import fig_plots as plots, fig_sequences as sequences, fig_followup as followup, fig_block_age as block_age

NAME = 'm5_unique_contribution_rule_based'
DEFAULT_OUT = data.BASE / 'pooled/session_strategy_taxonomy' / NAME
GROUP_COLORS = {0: '#9e9e9e', **{c: plots.COLORS[c-1] for c in (1, 2, 3)}}
FOLDERS = ['01_inputs', '02_session_tests', '03_labels', '04_strategy_report', '05_group_tables',
           '06_taxonomy_figures', '07_audit']


def json_write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=lambda v: v.item() if isinstance(v, np.generic) else str(v), allow_nan=False)+'\n')


class Display:
    """Quantities shown on the fingerprint/heatmap pages: L1 shares and total positive gain."""
    def __init__(self, gains, labels):
        self.positive = np.maximum(gains, 0)
        self.norm = self.positive.sum(axis=1)
        self.z = self.positive / (self.norm[:, None] + T.EPSILON)
        self.eligible = np.ones(len(gains), bool)
        q = labels.q_sensory_vs_action.to_numpy(float)
        self.theta = np.where(np.isfinite(q), 1 - q, np.nan)  # heatmap order: descending q


def readouts(raw, labels, tables):
    rows = []
    for model in core.MODELS:
        for r in raw.to_dict('records'):
            value = lambda name: r.get(f'param__{model}__{name}', np.nan)
            result = {key: r[key] for key in data.IDS}; result['model'] = model
            result['test_nll_on_common_trials'] = r['nll__'+model]
            result['test_nll_minus_full_m5'] = r['nll__'+model]-r['nll__'+core.FULL]
            if np.isfinite(value('w')):
                result.update(noise_sd_08=np.sqrt(value('w')*.8**2+value('s0')**2),
                              noise_sd_17=np.sqrt(value('w')*1.7**2+value('s0')**2), decision_bias_kappa=value('kappa'))
            for history in ('action', 'wsls'):
                alpha = value(f'alpha_{history}')
                if np.isfinite(alpha) and alpha > 0:
                    result[f'{history}_alpha'] = alpha
                    result[f'{history}_mean_update_lag'] = 1/alpha
            if np.isfinite(value('ah')):
                for age in (10, 23, 35):
                    result[f'hazard_{age}'] = expit(value('ah')+value('bh')*(age-23))
            rows.append(result)
    f = pd.DataFrame(rows); f.to_csv(tables/'functional_model_readouts.csv', index=False)
    tagged = labels[data.IDS+['cluster_label']].merge(f, on=data.IDS, validate='one_to_many')
    cols = [c for c in f if c not in data.IDS+['model']]
    tagged.groupby(['cluster_label', 'subject', 'model'])[cols].median().rename_axis(['group', 'subject', 'model']).to_csv(
        tables/'functional_parameter_profiles_by_group.csv')


def load_inputs(results, raw_root):
    """The 640 saved M5 fits and the raw behaviour files; nothing from any other analysis."""
    raw, gains, trials, pred_audit, paired_audit, paired, sources = data.collect(results)
    trials, rt_audit, raw_sources = data.raw_behavior(trials, raw_root)
    sources.update(raw_sources)
    if paired.common_evaluated.dtype != bool:
        paired['common_evaluated'] = data.binary_flags(paired.common_evaluated)
    return raw, gains, paired, trials, (pred_audit, paired_audit, rt_audit), sources


def methods_page(rule):
    fig = plt.figure(figsize=(16, 11))
    fig.suptitle('Rule-based strategy taxonomy: definitions', x=.055, y=.965, ha='left', fontsize=19, weight='bold')
    sections = [
        ('1  Unique NLL gain per mechanism',
         'Delta NLL(i,t,k) = NLL_reduced(-k)(i,t) - NLL_full(i,t) on the shared held-out trials; g(i,k) = mean over trials (nats/trial).\n'
         'Full A = sensory + action history + WSLS history + dynamic context. F/D/C/B each remove one mechanism.'),
        ('2  Session-local test (labels never depend on other sessions)',
         f'One-sided H0: mean gain <= 0. Moving-block bootstrap over the original trial timeline (block length {rule.block_length} trials;\n'
         f'masked trials keep their spacing), {rule.replicates:,} replicates, the same draws for all four mechanisms. p = (r+1)/(B+1).\n'
         f'Holm correction across the four mechanisms within each session (alpha = {rule.alpha}). Cohort-wide BH is exported as an annotation only.\n'
         'Block lengths 5, 20 and 40 are reported as a sensitivity check.'),
        ('3  Stage 1: primary regime',
         f'q = g+_sensory / (g+_sensory + g+_action).   Weak: neither sensory nor action significant.\n'
         f'C1 Sensory-dominant: q >= {rule.q_sensory}.   C3 Action-dominant: q <= {rule.q_action}.   C2 Mixed: otherwise.\n'
         'Dominance is among positive conditional ablation gains; shares are not fractions of behaviour.'),
        ('4  Stage 2: modulator tags (annotation; groups stay three)',
         f'+Dynamic / +WSLS iff Holm-significant AND g+ >= {rule.tag_magnitude} nats/trial AND share of total positive gain >= {rule.tag_share}.\n'
         'No tag means insufficient evidence under the rule, not absence of the mechanism.'),
        ('5  Label stability and reliability',
         'Stability = fraction of bootstrap replicates whose Stage-1 label matches (significance gate fixed); >= 0.8 is "confident".\n'
         'Split-half: Stage-1 labels from odd vs even task blocks of each session (point estimates); Cohen kappa reported.\n'
         'Behavior pages describe the same sessions that were labelled; they are descriptive, not independent validation.')]
    for (title, body), y in zip(sections, [.89, .75, .55, .38, .25]):
        fig.text(.055, y, title, fontsize=13, weight='bold', va='top')
        fig.text(.065, y-.035, body, fontsize=10.5, linespacing=1.6, va='top')
    return fig


def rt_transitions(trans, out, tables, pdf):
    fig, axes = plots.shell('Taxonomy (C1 Sensory | C2 Mixed | C3 Action): reaction time aligned to block transitions', 3, 4, size=(22, 15),
                            note='Same adjusted events as the choice page; rows split by current outcome. Pooled event mean +/- SEM; y scales vary.')
    records = []
    for row, outcome in enumerate(['All outcomes', 'Reward', 'Punish']):
        for col, (kind, cat) in enumerate([('S2L', 0), ('S2L', 1), ('L2S', 0), ('L2S', 1)]):
            e = trans[trans.kind.eq(kind) & trans.category_long.eq(cat)]
            if outcome != 'All outcomes':
                e = e[e.outcome.eq(outcome)]
            records.extend(plots.plot_event(axes[row, col], e, 3, f'{kind} / category {cat} / {outcome}', value='latency_s'))
    plots.footer(fig, 'Warm-up, pre-choice negative lick times and invalid scalar RT excluded without removing timeline positions.\nOpen -1 marker copies previous eligible matching-category trial; overlapping events and pooled SEM are descriptive.')
    plots.save(fig, out/'8_reaction_time_transitions', pdf)
    trans.to_csv(tables/'K3_rt_transition_events.csv', index=False)
    pd.concat(records, ignore_index=True).to_csv(tables/'K3_rt_transition_summary.csv', index=False)


def report(raw, gains, geom, ll, trials, observed, rule, out):
    """Nine-page behavioural report for the three strategy groups."""
    tables, dest, k = out/'05_group_tables', out/'04_strategy_report', 3
    readouts(raw, ll, tables)
    tagged = behavior.attach(trials, ll)
    trans, rare = behavior.event_tables(tagged)
    trans.to_csv(tables/'K3_choice_transition_events.csv', index=False); rare.to_csv(tables/'K3_choice_rare_events.csv', index=False)
    pages = []
    with PdfPages(dest/'strategy_report.pdf') as pdf:
        fig, profile, behaviour = plots.fingerprint(raw, gains, geom, ll, observed, k)
        plots.save(fig, dest/'1_fingerprint', pdf)
        plots.save(methods_page(rule), dest/'2_methods', pdf)
        plots.save(plots.gain_details(raw, gains, ll, k), dest/'3_gains_raw_units', pdf)
        fig, order = plots.session_heatmap(raw, gains, geom, ll, k)
        plots.save(fig, dest/'4_session_heatmap', pdf)
        fig, choices = plots.choice_page(tagged, k, trans, rare)
        plots.save(fig, dest/'5_choice_behavior', pdf)
        fig, bins = plots.reaction_page(tagged, k)
        plots.save(fig, dest/'6_reaction_time', pdf)
        plots.rt_extension(tagged, k, dest, tables, pdf)
        rt_transitions(trans, dest, tables, pdf)
    rt_files(dest)
    for i, name in enumerate(['fingerprint', 'methods', 'gains_raw_units', 'session_heatmap', 'choice_behavior',
                              'reaction_time', 'reaction_time_mean_sem', 'reaction_time_shared_bins',
                              'reaction_time_transitions'], 1):
        pages.append(dict(page=i, analysis=name, pdf='04_strategy_report/strategy_report.pdf'))
    pd.DataFrame(pages).to_csv(tables/'report_pages.csv', index=False)
    profile.to_csv(tables/'normalized_profiles_equal_mouse.csv', index=False)
    behaviour.to_csv(tables/'behavior_profiles_equal_mouse.csv', index=False)
    order.to_csv(tables/'session_heatmap_order.csv', index=False)
    choices.to_csv(tables/'choice_behavior_binned.csv', index=False)
    bins.to_csv(tables/'reaction_time_binned.csv', index=False)
    signed = pd.DataFrame(gains, columns=core.FEATURES).assign(subject=raw.subject, cluster_label=ll.cluster_label)
    plots.means_equal_mouse(signed[signed.cluster_label.gt(0)], list(core.FEATURES)).reset_index().to_csv(
        tables/'gain_profiles_equal_mouse.csv', index=False)
    sequences.run(tagged, ll, dest/'sequence_performance')
    return tagged


def taxonomy_figures(labels, tests, grid, split, rule, out):
    folder = out/'06_taxonomy_figures'
    mice = list(plots.MOUSE_MARKERS)
    with PdfPages(folder/'taxonomy_overview.pdf') as pdf:
        # 1. Sensory vs action gain plane with the fixed cuts.
        fig, ax = plots.shell('Sessions in the sensory-action gain plane with the fixed Stage-1 cuts', 1, 2, size=(18, 8),
                              note=f'Lines: q = {rule.q_sensory} and q = {rule.q_action}. Open markers: boundary sessions (stability < 0.8). Grey: Weak.')
        lim = 1.05*max(labels.g_positive_sensory.max(), labels.g_positive_action.max())
        for c, g in labels.groupby('cluster_label'):
            for mouse, marker in plots.MOUSE_MARKERS.items():
                h = g[g.subject.eq(mouse)]
                for conf, face in [('confident', GROUP_COLORS[c]), ('boundary', 'white')]:
                    hh = h[h.confidence.eq(conf)]
                    ax[0, 0].scatter(hh.g_positive_sensory, hh.g_positive_action, marker=marker, s=40,
                                     facecolors=face, edgecolors=GROUP_COLORS[c], linewidths=1.2)
        x = np.linspace(0, lim, 50)
        for q in (rule.q_sensory, rule.q_action):
            ax[0, 0].plot(x, x*(1-q)/q, color='.4', ls='--', lw=1)
        ax[0, 0].set_xlim(0, lim); ax[0, 0].set_ylim(0, lim); ax[0, 0].set_aspect('equal')
        ax[0, 0].set_xlabel('g+ sensory (nats/trial)'); ax[0, 0].set_ylabel('g+ action history (nats/trial)')
        handles = [plt.Line2D([], [], marker='o', ls='', color=GROUP_COLORS[c], label=T.GROUPS[c]) for c in (1, 2, 3, 0)]
        handles += [plt.Line2D([], [], marker=m, ls='', color='.3', label=s) for s, m in plots.MOUSE_MARKERS.items()]
        ax[0, 0].legend(handles=handles, fontsize=8, frameon=False)
        ax[0, 1].hist([labels.q_sensory_vs_action[labels.cluster_label.eq(c)].dropna() for c in (1, 2, 3, 0)],
                      bins=np.linspace(0, 1, 26), stacked=True, color=[GROUP_COLORS[c] for c in (1, 2, 3, 0)],
                      label=[T.GROUPS[c] for c in (1, 2, 3, 0)])
        for q in (rule.q_sensory, rule.q_action):
            ax[0, 1].axvline(q, color='.4', ls='--')
        ax[0, 1].set_xlabel('q = g+ sensory / (g+ sensory + g+ action)'); ax[0, 1].set_ylabel('Sessions'); ax[0, 1].legend(fontsize=8)
        ax[0, 1].set_title('Distribution of q: a continuum or separate modes?')
        plots.footer(fig, 'Weak sessions have neither sensory nor action gain significantly > 0 (session-local Holm). Their q is shown for reference only.')
        plots.save(fig, folder/'01_gain_plane', pdf)
        # 2. Counts and tags.
        fig, ax = plots.shell('Group sizes by mouse and full labels with modulator tags', 1, 2, size=(18, 7))
        counts = pd.crosstab(labels.group, labels.subject).reindex([T.GROUPS[c] for c in (1, 2, 3, 0)], fill_value=0)
        plots.matrix(ax[0, 0], counts, counts.columns, counts.index, 'Sessions per group and mouse', 0, None, 'Blues', '.0f')
        full = labels.full_label.value_counts()
        ax[0, 1].barh(full.index[::-1], full.values[::-1], color='.45'); ax[0, 1].set_xlabel('Sessions'); ax[0, 1].set_title('Full labels (Stage 1 + Stage 2 tags)')
        plots.footer(fig, 'Tags: Holm-significant AND g+ >= %.3f nats/trial AND share >= %.2f. Mechanisms significant per session: ' % (rule.tag_magnitude, rule.tag_share)
                     + ', '.join(f'{n} {int(labels["significant_"+n].sum())}' for n in T.SHORT) + ' of %d.' % len(labels))
        plots.save(fig, folder/'02_group_counts', pdf)
        # 3. Label stability.
        fig, ax = plots.shell('Bootstrap label stability', 1, 2, size=(18, 7),
                              note='Fraction of block-bootstrap replicates reproducing the Stage-1 label. Describes resampling stability, not a probability of a true strategy.')
        for c in (1, 2, 3, 0):
            ax[0, 0].hist(labels.label_stability[labels.cluster_label.eq(c)], bins=np.linspace(0, 1, 21), alpha=.7,
                          color=GROUP_COLORS[c], label=T.GROUPS[c])
        ax[0, 0].axvline(.8, color='.4', ls='--'); ax[0, 0].set_xlabel('Label stability'); ax[0, 0].set_ylabel('Sessions'); ax[0, 0].legend(fontsize=8)
        ax[0, 1].scatter(labels.q_sensory_vs_action, labels.label_stability, c=[GROUP_COLORS[c] for c in labels.cluster_label], s=30)
        for q in (rule.q_sensory, rule.q_action):
            ax[0, 1].axvline(q, color='.4', ls='--')
        ax[0, 1].set_xlabel('q'); ax[0, 1].set_ylabel('Label stability'); ax[0, 1].set_title('Instability concentrates near the cuts')
        plots.footer(fig, f'Confident: {int(labels.confidence.eq("confident").sum())}; boundary: {int(labels.confidence.eq("boundary").sum())} of {len(labels)} sessions.')
        plots.save(fig, folder/'03_label_stability', pdf)
        # 4. Threshold sensitivity.
        fig, ax = plots.shell('Threshold sensitivity of Stage 1', 1, 4, size=(24, 6.5),
                              note='Rows: sensory cut (q >= value). Columns: action cut (q <= value). Primary rule marked in the agreement panel.')
        for a, name in zip(ax[0], ['Sensory-dominant', 'Mixed', 'Action-dominant', 'agreement_with_primary']):
            m = grid.pivot(index='q_sensory', columns='q_action', values=name)
            plots.matrix(a, m, [f'{v:.2f}' for v in m.columns], [f'{v:.2f}' for v in m.index], name.replace('_', ' '),
                         0, 1 if name.startswith('agreement') else None, 'viridis', '.2f' if name.startswith('agreement') else '.0f', annotate=True)
        plots.save(fig, folder/'04_threshold_sensitivity', pdf)
        # 5. Trajectories.
        fig, ax = plots.shell('Strategy across held-out sessions within each mouse', 2, 2, size=(17, 11),
                              note='q per session in window_id order, colored by group. Dashed lines: fixed cuts. Open markers: boundary sessions.')
        for a, mouse in zip(ax.flat, mice):
            g = labels[labels.subject.eq(mouse)].sort_values('window_id')
            a.plot(g.window_id, g.q_sensory_vs_action, color='.75', lw=1, zorder=1)
            for c in (1, 2, 3, 0):
                h = g[g.cluster_label.eq(c)]
                a.scatter(h.window_id, h.q_sensory_vs_action, s=40, zorder=2, label=T.GROUPS[c],
                          facecolors=[GROUP_COLORS[c] if v == 'confident' else 'white' for v in h.confidence], edgecolors=GROUP_COLORS[c])
            for q in (rule.q_sensory, rule.q_action):
                a.axhline(q, color='.4', ls='--', lw=.8)
            a.set_ylim(-.03, 1.03); a.set_title(mouse); a.set_xlabel('window_id'); a.set_ylabel('q (1 = sensory, 0 = action)')
            a.legend(fontsize=7, frameon=False, ncol=4)
        plots.save(fig, folder/'05_trajectories', pdf)
        # 6. Reliability and inference checks.
        fig, ax = plots.shell('Reliability checks: split-half and block length', 1, 3, size=(22, 7))
        sh = pd.crosstab(split.label_odd, split.label_even).rename(index=T.GROUPS, columns=T.GROUPS)
        kap, agree, n = T.kappa(split.label_odd, split.label_even)
        plots.matrix(ax[0, 0], sh, [f'even: {c}' for c in sh.columns], [f'odd: {c}' for c in sh.index],
                     f'Split-half labels: agreement {agree:.2f}, kappa {kap:.2f} (n={n})', 0, None, 'Blues', '.0f')
        ax[0, 1].scatter(split.q_odd, split.q_even, s=25, c=[GROUP_COLORS[c] for c in labels.set_index('session_id').loc[split.session_id].cluster_label])
        ax[0, 1].plot([0, 1], [0, 1], color='.5', ls=':'); ax[0, 1].set_xlabel('q from odd task blocks'); ax[0, 1].set_ylabel('q from even task blocks')
        r = pd.Series(split.q_odd).corr(pd.Series(split.q_even)); ax[0, 1].set_title(f'Split-half q (r = {r:.2f})')
        agree_l = [float((labels[f'label_block_length_{L}'] == labels.cluster_label).mean()) for L in (5, 10, 20, 40)]
        ax[0, 2].bar([str(L) for L in (5, 10, 20, 40)], agree_l, color='.45'); ax[0, 2].set_ylim(0, 1.02)
        ax[0, 2].set_xlabel('Bootstrap block length (trials)'); ax[0, 2].set_ylabel('Label agreement with primary (L=%d)' % rule.block_length)
        ax[0, 2].set_title('Sensitivity to block length')
        plots.footer(fig, 'Split-half uses roughly half the trials per estimate, so it is a conservative (lower-bound-like) reliability check of the full-session label.')
        plots.save(fig, folder/'06_reliability', pdf)


def rt_files(dest):
    """Name the extended RT pages consistently with the report page numbers."""
    for name in ('7_reaction_time_mean_sem', '7_reaction_time_mean_sd', '7_reaction_time_shared_bins'):
        assert (dest/f'{name}.pdf').is_file(), name


def write_readme(out, labels, rule, split):
    kap, agree, n = T.kappa(split.label_odd, split.label_even)
    counts = labels.group.value_counts()
    (out/'README.md').write_text(f"""# M5 session strategy taxonomy: dominant unique contribution (rule-based)

Run from the repository root with `python -B -m post_analysis.m5_strategy_taxonomy`.

A supervised, rule-based separation of the {len(labels)} held-out sessions (MC06, MC07, MC08, YH24LG)
by which mechanism uniquely dominates prediction. Inputs are the saved M5 fits only: the full model
A (sensory + action history + WSLS history + dynamic context) and four reduced models F/D/C/B, each
without one mechanism. For trial t of session i, the unique gain of mechanism k is
NLL(reduced without k) - NLL(full) on the trials evaluated by all five models; g(i,k) is its session mean.
Each session is labelled from its own trials only, so labels never change when sessions are added or removed.

Rule (thresholds configurable in `post_analysis/m5_strategy_taxonomy/taxonomy.py::Rule`):
- Test: one-sided mean gain > 0 by moving-block bootstrap on the original trial timeline (block length {rule.block_length},
  {rule.replicates:,} replicates, shared draws across mechanisms); Holm across the four mechanisms within the session,
  alpha {rule.alpha}. Cohort-wide BH is exported as an annotation only.
- Stage 1: q = g+_sensory / (g+_sensory + g+_action). Weak if neither sensory nor action is significant.
  C1 Sensory-dominant q >= {rule.q_sensory}; C3 Action-dominant q <= {rule.q_action}; C2 Mixed otherwise.
- Stage 2 tags: +Dynamic / +WSLS if significant AND g+ >= {rule.tag_magnitude} nats/trial AND share of total positive gain >= {rule.tag_share}.
  Tags annotate sessions; the report keeps three groups.

Result: Sensory-dominant {counts.get('Sensory-dominant', 0)}, Mixed {counts.get('Mixed', 0)}, Action-dominant {counts.get('Action-dominant', 0)}, Weak {counts.get('Weak', 0)}.
Tags: +Dynamic {int(labels.tag_dynamic.sum())}, +WSLS {int(labels.tag_wsls.sum())}. Boundary sessions (label stability < 0.8): {int(labels.confidence.eq('boundary').sum())}.
Split-half (odd vs even task blocks) agreement {agree:.2f}, kappa {kap:.2f}: read the labels together with the continuous q and stability.

- `01_inputs`: signed and positive gains, shares, q, theta.
- `02_session_tests`: per session x mechanism gain, bootstrap SE, one-sided 95% bound, raw and Holm p (block lengths 5/10/20/40), cohort BH annotation.
- `03_labels`: `session_strategy_labels.csv` (group, tags, stability, confidence, split-half) and the threshold grid. `session_groups.csv` at the top level.
- `04_strategy_report/strategy_report.pdf` (9 pages): fingerprint, definitions, signed gains, session heatmap, choices
  (psychometrics, block-transition and rare-aligned performance), RT by duration, RT mean +/- SEM, RT shared bins, RT at block transitions;
  individual page PDFs; `sequence_performance/`.
- `05_group_tables`: every plotted behavioural number. `06_taxonomy_figures/taxonomy_overview.pdf` (6 pages): gain plane, counts,
  stability, thresholds, trajectories, reliability. `07_audit`: input audits and source hashes.
- `08_hypothesis_followup`, `10_block_age_and_sequences`: observed-behaviour follow-ups and the block-age/sequence report for the three groups.

PDF only. Behaviour describes the same sessions that were labelled; it is descriptive, not independent validation.
""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path, default=data.REPO / 'results_sliding_window')
    parser.add_argument('--raw-root', type=Path, default=data.RAW_ROOT)
    parser.add_argument('--replicates', type=int, default=10000)
    parser.add_argument('--block-bootstrap', type=int, default=1000)
    parser.add_argument('--scan-bootstrap', type=int, default=2000)
    args = parser.parse_args()
    rule = T.Rule(replicates=args.replicates)
    out = DEFAULT_OUT
    if out.exists():
        parser.error(f'Output already exists: {out}. Archive it before running again.')
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = out.with_name(out.name + '.lock')
    try:
        lock.mkdir()
    except FileExistsError:
        parser.error(f'Another taxonomy run may be running: {lock}')
    try:
        stage = Path(tempfile.mkdtemp(prefix=out.name + '.staging_', dir=out.parent))
        print('STAGING', stage, flush=True)
        for folder in FOLDERS:
            (stage/folder).mkdir()
        code = {str(p.resolve()): data.sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
        with threadpool_limits(limits=1):
            raw, gains, paired, trials, audits, sources = load_inputs(args.results_root, args.raw_root)
            print('Loaded', len(raw), 'sessions', flush=True)
            sessions = T.session_differences(paired)
            labels, tests = T.classify(sessions, rule)
            labels = raw[data.IDS].merge(labels, on=['subject', 'session_id'], how='left', validate='one_to_one')
            if labels.cluster_label.isna().any():
                raise ValueError('Session without taxonomy label')
            np.testing.assert_allclose(gains, labels[[f'g_{n}' for n in T.SHORT]].to_numpy(), rtol=0, atol=1e-12)
            grid = T.threshold_grid(labels)
            split = T.split_half(sessions, rule)
            print('Groups:', labels.group.value_counts().to_dict(), flush=True)
            pd.concat([raw[data.IDS], pd.DataFrame(gains, columns=core.FEATURES)], axis=1).to_csv(stage/'01_inputs/signed_feature_values.csv', index=False)
            labels[data.IDS + [c for c in labels if c.startswith(('g_positive_', 'share_'))] + ['q_sensory_vs_action', 'theta_deg']].to_csv(
                stage/'01_inputs/shares_q_theta.csv', index=False)
            raw.to_csv(stage/'01_inputs/window_metrics_parameters.csv', index=False)
            tests.to_csv(stage/'02_session_tests/mechanism_tests.csv', index=False)
            json_write(stage/'02_session_tests/rule.json', T.rule_dict(rule))
            labels = labels.merge(split, on=['subject', 'session_id'], validate='one_to_one')
            labels.to_csv(stage/'03_labels/session_strategy_labels.csv', index=False)
            grid.to_csv(stage/'03_labels/threshold_sensitivity.csv', index=False)
            pd.DataFrame(dict(subject=labels.subject, session_id=labels.session_id, four_share_rule_80_60=T.original_rule(labels),
                              taxonomy=labels.cluster_label)).to_csv(stage/'03_labels/four_share_rule_comparison.csv', index=False)
            ll = labels[data.IDS + ['cluster_label', 'group']].assign(K=3)
            ll.to_csv(stage/'session_groups.csv', index=False)
            for name, frame in zip(['prediction_input_audit', 'paired_test_trial_audit', 'reaction_time_input_audit'], audits):
                frame.to_csv(stage/f'07_audit/{name}.csv', index=False)
            paired.to_csv(stage/'07_audit/paired_test_trial_losses.csv', index=False)
            trials.to_csv(stage/'07_audit/reaction_time_trials.csv', index=False)
            observed = behavior.interpretation_metrics(trials)
            observed.to_csv(stage/'05_group_tables/observed_session_metrics.csv', index=False)
            tagged = report(raw, gains, Display(gains, labels), ll, trials, observed, rule, stage)
            followup.run(tagged, ll, stage/'08_hypothesis_followup')
            taxonomy_figures(labels, tests, grid, split, rule, stage)
            block_age.run(trials, ll, stage, args.block_bootstrap, args.scan_bootstrap, 3)
            write_readme(stage, labels, rule, split)
        stray = [str(p) for p in stage.rglob('*') if p.suffix.lower() in {'.png', '.svg'}]
        if stray:
            raise RuntimeError(f'PNG/SVG produced: {stray[:5]}')
        pages = {str(p.relative_to(stage)): len(PdfReader(p).pages) for p in sorted(stage.rglob('*.pdf'))}
        for name, count in {'04_strategy_report/strategy_report.pdf': 9, '06_taxonomy_figures/taxonomy_overview.pdf': 6,
                            '10_block_age_and_sequences/block_age_and_sequence_report.pdf': 13,
                            '08_hypothesis_followup/hypothesis_followup_all_groups.pdf': 8}.items():
            if pages.get(name) != count:
                raise RuntimeError(f'{name}: expected {count} pages, found {pages.get(name)}')
        sources.update(code)
        changed = [p for p, h in sources.items() if data.sha(p) != h]
        if changed:
            raise RuntimeError(f'Inputs or code changed during the run: {changed[:5]}')
        json_write(stage/'07_audit/source_manifest.json', [dict(path=p, sha256=h) for p, h in sorted(sources.items())])
        json_write(stage/'completion.json', dict(complete=True, n_sessions=len(labels), groups=labels.group.value_counts().to_dict(),
                   rule=T.rule_dict(rule), pdf_pages=pages,
                   versions=dict(numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__)))
        stage.rename(out)
        print('PUBLISHED', out, flush=True)
    except BaseException:
        if 'stage' in locals():
            print('Incomplete staging retained for diagnosis:', stage, flush=True)
        raise
    finally:
        lock.rmdir()
