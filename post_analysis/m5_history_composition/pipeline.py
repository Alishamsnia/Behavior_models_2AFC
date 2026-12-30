"""Joint-model history composition of M5 held-out sessions (rule-based, PDF only).

Run from the repository root: python -B -m post_analysis.m5_history_composition
Inputs: the saved fits of the five M5 models and the raw behaviour files. No model is refitted.
The frozen fitted joint M5 is re-evaluated on each held-out session for the eight on/off
combinations of its three history components (see coalitions.py); labels come from
session-local tests of the resulting contributions (see stats.py).
"""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pypdf import PdfReader
from threadpoolctl import threadpool_limits

from . import core, data, behavior, coalitions
from . import stats as T
from . import fig_plots as plots, fig_sequences as sequences, fig_block_age as block_age, fig_block_age_report

NAME = 'm5_joint_model_history_composition'
DEFAULT_OUT = data.BASE / 'pooled/session_strategy_taxonomy' / NAME
TAXONOMY = data.BASE / 'pooled/session_strategy_taxonomy/m5_unique_contribution_rule_based'
FOLDERS = ['01_inputs', '02_session_tests', '03_labels', '04_composition_report', '05_group_tables',
           '06_composition_figures', '07_audit']
COMP_LABEL = {'action': 'Action history', 'wsls': 'WSLS / feedback', 'dynamic': 'Dynamic context'}
COMP_COLOR = {'action': '#4477AA', 'wsls': '#CCBB44', 'dynamic': '#AA3377'}


def json_write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=lambda v: v.item() if isinstance(v, np.generic) else str(v), allow_nan=False)+'\n')


class Display:
    """Fingerprint/heatmap quantities: shares of positive Shapley history contribution and total history."""
    def __init__(self, labels):
        shap = labels[[f'shapley_{k}' for k in core.COMPONENTS]].to_numpy(float)
        positive = np.maximum(shap, 0)
        self.z = np.column_stack([positive / (positive.sum(axis=1, keepdims=True) + T.EPSILON), np.full(len(shap), np.nan)])
        self.norm = labels.history_total.to_numpy(float)
        self.eligible = np.ones(len(labels), bool)
        self.theta = -self.norm  # heatmap order: descending total history contribution


def rt_transitions(trans, k, out, tables, pdf):
    fig, axes = plots.shell(f'{plots.TITLE}: reaction time aligned to block transitions', 3, 4, size=(22, 15),
                            note='Same adjusted events as the choice page; rows split by current outcome. Pooled event mean +/- SEM; y scales vary.')
    records = []
    for row, outcome in enumerate(['All outcomes', 'Reward', 'Punish']):
        for col, (kind, cat) in enumerate([('S2L', 0), ('S2L', 1), ('L2S', 0), ('L2S', 1)]):
            e = trans[trans.kind.eq(kind) & trans.category_long.eq(cat)]
            if outcome != 'All outcomes':
                e = e[e.outcome.eq(outcome)]
            records.extend(plots.plot_event(axes[row, col], e, k, f'{kind} / category {cat} / {outcome}', value='latency_s'))
    plots.footer(fig, 'Warm-up, pre-choice negative lick times and invalid scalar RT excluded without removing timeline positions.\nOpen -1 marker copies previous eligible matching-category trial; overlapping events and pooled SEM are descriptive.')
    plots.save(fig, out/'8_reaction_time_transitions', pdf)
    trans.to_csv(tables/'group_rt_transition_events.csv', index=False)
    if records:
        pd.concat(records, ignore_index=True).to_csv(tables/'group_rt_transition_summary.csv', index=False)


def methods_page(rule, names):
    fig = plt.figure(figsize=(16, 11))
    fig.suptitle('Joint-model history composition: definitions', x=.055, y=.965, ha='left', fontsize=19, weight='bold')
    sections = [
        ('1  Contribution of each history strategy inside the fitted joint M5',
         'Fitted prior: rho = a rho_action + b rho_WSLS + (1-a-b) rho_dynamic. For a coalition S of components, frozen parameters:\n'
         'rho_S = 0.5 + sum_{k in S} w_k (rho_k - 0.5). Empty S = neutral prior; full S reproduces the saved M5 predictions exactly.\n'
         'Per held-out trial: total history H = NLL(none) - NLL(full); last-in(k) = NLL(full without k) - NLL(full);\n'
         'Shapley(k) averages k\'s marginal loss reduction over all orders; the three Shapley values add up exactly to H.'),
        ('2  Session-local tests (labels never depend on other sessions)',
         f'One-sided mean > 0 by moving-block bootstrap on the original trial timeline (block length {rule.block_length}, final block truncated,\n'
         f'{rule.replicates:,} replicates, shared draws, seed from the session id). Holm across the three Shapley tests (alpha {rule.alpha}).\n'
         'Block lengths 5, 20 and 40 are reported as a sensitivity check; cohort-wide BH is an annotation only.'),
        ('3  Labels',
         f'No-history: H not significant.  Component k supported: Holm-significant Shapley(k) >= {rule.floor} nats/trial.\n'
         f'Action-history / Dynamic-context / WSLS-feedback: supported and >= {rule.dominance:.0%} of the positive Shapley history contribution.\n'
         'Mixed-history: two or more supported components, none dominant.  Uncertain: H significant but no rule above applies.\n'
         'Report groups: ' + ', '.join(f'C{i} {n}' for i, n in enumerate(names, 1)) + '. Uncertain sessions are excluded from the behaviour pages.'),
        ('4  Interpretation',
         'Frozen scores measure how much the fitted model relies on a component for held-out prediction, conditional on observed history.\n'
         'They do not prove the animal uses a mechanism. A component with zero fitted weight receives exactly zero credit.\n'
         'M5 "WSLS" is a category-feedback history (no separate win-stay / lose-shift asymmetry).\n'
         'Behaviour pages describe the same sessions that were labelled; descriptive, not independent validation.')]
    for (title, body), y in zip(sections, [.89, .66, .49, .27]):
        fig.text(.055, y, title, fontsize=13, weight='bold', va='top')
        fig.text(.065, y-.035, body, fontsize=10.5, linespacing=1.6, va='top')
    return fig


def report(raw, scores, display, ll, trials, observed, rule, names, out):
    tables, dest, k = out/'05_group_tables', out/'04_composition_report', len(names)
    tagged = behavior.attach(trials, ll)
    trans, rare = behavior.event_tables(tagged)
    trans.to_csv(tables/'group_choice_transition_events.csv', index=False); rare.to_csv(tables/'group_choice_rare_events.csv', index=False)
    with PdfPages(dest/'composition_report.pdf') as pdf:
        fig, profile, behaviour = plots.fingerprint(raw, scores, display, ll, observed, k)
        plots.save(fig, dest/'1_fingerprint', pdf)
        plots.save(methods_page(rule, names), dest/'2_methods', pdf)
        plots.save(plots.gain_details(raw, scores, ll, k), dest/'3_contributions', pdf)
        fig, order = plots.session_heatmap(raw, scores, display, ll, k)
        plots.save(fig, dest/'4_session_heatmap', pdf)
        fig, choices = plots.choice_page(tagged, k, trans, rare)
        plots.save(fig, dest/'5_choice_behavior', pdf)
        fig, bins = plots.reaction_page(tagged, k)
        plots.save(fig, dest/'6_reaction_time', pdf)
        plots.rt_extension(tagged, k, dest, tables, pdf)
        rt_transitions(trans, k, dest, tables, pdf)
    profile.to_csv(tables/'share_profiles_equal_mouse.csv', index=False)
    behaviour.to_csv(tables/'behavior_profiles_equal_mouse.csv', index=False)
    order.to_csv(tables/'session_heatmap_order.csv', index=False)
    choices.to_csv(tables/'choice_behavior_binned.csv', index=False)
    bins.to_csv(tables/'reaction_time_binned.csv', index=False)
    sequences.run(tagged, ll, dest/'sequence_performance')
    return tagged


def signatures(trials):
    """Per-session behavioural signatures (not used for labelling)."""
    rows = []
    for (subject, session), g in trials.groupby(['subject', 'session_id'], sort=False):
        g = g.sort_values('source_trial_index')
        valid = (g.choice_eligible & g.warm_up.eq(0)).to_numpy()
        choice, correct = g.choice_long.to_numpy(float), g.correct.to_numpy(float)
        prev = np.r_[False, valid[:-1]] & valid
        stay = np.r_[np.nan, choice[1:] == choice[:-1]].astype(float)
        win = np.r_[np.nan, correct[:-1]]
        p_win = np.nanmean(stay[prev & (win == 1)]) if (prev & (win == 1)).any() else np.nan
        p_lose = np.nanmean(stay[prev & (win == 0)]) if (prev & (win == 0)).any() else np.nan
        biased = valid & g.true_block.isin(['S', 'L']).to_numpy()
        toward = (choice == (g.true_block.to_numpy() == 'L')).astype(float)
        age = g.true_run_length.to_numpy(float)
        early, late = biased & (age <= 8), biased & (age >= 20)
        rows.append(dict(subject=subject, session_id=session, p_stay_after_win=p_win, p_stay_after_loss=p_lose,
                         wsls_index=p_win - p_lose, p_stay=np.nanmean(stay[prev]),
                         block_bias=np.mean(toward[biased]) if biased.any() else np.nan,
                         block_bias_late_minus_early=(np.mean(toward[late]) - np.mean(toward[early])) if late.any() and early.any() else np.nan))
    return pd.DataFrame(rows)


def composition_figures(labels, info, refit, sig, regime, grid, split, rule, names, out):
    folder = out/'06_composition_figures'
    gcolor = {n: plots.COLORS[i] for i, n in enumerate(names)}
    gcolor['Uncertain'] = '#9e9e9e'
    colors = labels.history_group.map(gcolor).fillna('#9e9e9e')
    m = labels.merge(info, on=['subject', 'session_id', 'window_id'], validate='one_to_one')
    with PdfPages(folder/'composition_overview.pdf') as pdf:
        # 1. Weights vs held-out Shapley.
        fig, ax = plots.shell('Fitted mixture weight vs held-out joint-model contribution', 1, 3, size=(20, 6.8),
                              note='Each point is a held-out session. A component can carry fitted weight without improving held-out prediction.')
        for a, k in zip(ax[0], core.COMPONENTS):
            a.scatter(m[f'weight_{k}'], m[f'shapley_{k}'], c=colors, s=26)
            a.axhline(0, color='.5', ls=':'); a.axhline(rule.floor, color='.5', ls='--', lw=.8)
            a.set_xlabel(f'Fitted weight ({COMP_LABEL[k]})'); a.set_ylabel('Held-out Shapley (nats/trial)')
            a.set_title(f'{COMP_LABEL[k]}: supported in {int(m[f"supported_{k}"].sum())} sessions')
        plots.footer(fig, f'Dashed line: practical floor {rule.floor} nats/trial. Colors: report groups; grey: Uncertain.')
        plots.save(fig, folder/'01_weight_vs_contribution', pdf)
        # 2. In-sample vs held-out.
        fig, ax = plots.shell('In-sample (training sessions) vs held-out Shapley contribution', 1, 3, size=(20, 6.8),
                              note='Same frozen decomposition on the window\'s training sessions (in-sample, optimistic) and on the held-out session.')
        for a, k in zip(ax[0], core.COMPONENTS):
            a.scatter(m[f'train_shapley_{k}'], m[f'shapley_{k}'], c=colors, s=26)
            lim = [min(m[f'train_shapley_{k}'].min(), m[f'shapley_{k}'].min()), max(m[f'train_shapley_{k}'].max(), m[f'shapley_{k}'].max())]
            a.plot(lim, lim, color='.5', ls=':'); a.axhline(0, color='.7', lw=.7); a.axvline(0, color='.7', lw=.7)
            a.set_xlabel('In-sample Shapley (nats/trial)'); a.set_ylabel('Held-out Shapley (nats/trial)'); a.set_title(COMP_LABEL[k])
        plots.save(fig, folder/'02_in_sample_vs_held_out', pdf)
        # 3. Frozen vs refit.
        fig, ax = plots.shell('Frozen joint-model last-in contribution vs refit leave-one-out gain', 1, 3, size=(20, 6.8),
                              note='Refit gain: separately fitted model without k minus full. Frozen last-in: the same fitted full model with k set to neutral.')
        rf = m.merge(refit, on=['subject', 'session_id'], validate='one_to_one')
        for a, (k, col) in zip(ax[0], [('action', 'action_history_total'), ('wsls', 'wsls_history_total'), ('dynamic', 'dynamic_context_total')]):
            a.scatter(rf[col], rf[f'last_in_{k}'], c=colors, s=26)
            lim = [min(rf[col].min(), rf[f'last_in_{k}'].min()), max(rf[col].max(), rf[f'last_in_{k}'].max())]
            a.plot(lim, lim, color='.5', ls=':'); a.set_xlabel('Refit leave-one-out gain'); a.set_ylabel('Frozen last-in contribution'); a.set_title(COMP_LABEL[k])
        plots.footer(fig, 'Points above the diagonal: refitting compensated for the removed component. Below: the frozen model leans on it less than a refit would.')
        plots.save(fig, folder/'03_frozen_vs_refit', pdf)
        # 4. Counts, stability, block length, thresholds.
        fig, ax = plots.shell('Labels: counts by mouse, stability, block length and thresholds', 1, 4, size=(26, 7))
        order = [T.GROUPS[c] for c in (1, 2, 3, 4, 5, 0)]
        counts = pd.crosstab(labels.history_group, labels.subject).reindex(order, fill_value=0)
        plots.matrix(ax[0, 0], counts, counts.columns, counts.index, 'Sessions per label and mouse', 0, None, 'Blues', '.0f', annotate=True)
        ax[0, 1].hist(labels.label_stability, bins=np.linspace(0, 1, 21), color='.45'); ax[0, 1].axvline(.8, color='.3', ls='--')
        ax[0, 1].set_xlabel('Bootstrap label stability'); ax[0, 1].set_ylabel('Sessions')
        agree = [float((labels[f'label_block_length_{L}'] == labels.history_label).mean()) for L in (5, 10, 20, 40)]
        ax[0, 2].bar(['5', '10', '20', '40'], agree, color='.45'); ax[0, 2].set_ylim(0, 1.02)
        ax[0, 2].set_xlabel('Bootstrap block length'); ax[0, 2].set_ylabel(f'Agreement with L={rule.block_length}')
        g = grid.set_index(['dominance', 'floor'])[[T.GROUPS[c] for c in (1, 2, 3, 4)]]
        plots.matrix(ax[0, 3], g, list(g.columns), [f'{d:.1f} / {f:.4f}' for d, f in g.index], 'Counts across dominance / floor', 0, None, 'viridis', '.0f', annotate=True)
        kap, ag, n = T.kappa(split.label_odd, split.label_even)
        plots.footer(fig, f'Split-half (odd vs even task blocks, point estimates and floor only): agreement {ag:.2f}, kappa {kap:.2f} (n={n}).')
        plots.save(fig, folder/'04_label_checks', pdf)
        # 5. Trajectories.
        fig, ax = plots.shell('History contribution across held-out sessions within each mouse', 2, 2, size=(17, 11),
                              note='Stacked Shapley contributions (nats/trial) per session in window_id order; marker = label.')
        for a, mouse in zip(ax.flat, plots.MOUSE_MARKERS):
            g = labels[labels.subject.eq(mouse)].sort_values('window_id')
            bottom_pos, bottom_neg = np.zeros(len(g)), np.zeros(len(g))
            for k in core.COMPONENTS:
                v = g[f'shapley_{k}'].to_numpy()
                a.bar(g.window_id, np.where(v > 0, v, 0), bottom=bottom_pos, color=COMP_COLOR[k], label=COMP_LABEL[k], width=.8)
                a.bar(g.window_id, np.where(v < 0, v, 0), bottom=bottom_neg, color=COMP_COLOR[k], width=.8, alpha=.5)
                bottom_pos += np.where(v > 0, v, 0); bottom_neg += np.where(v < 0, v, 0)
            a.scatter(g.window_id, bottom_pos + .005, c=g.history_group.map(gcolor).fillna('#9e9e9e'), s=18, zorder=3)
            a.axhline(0, color='.4', lw=.7); a.set_title(mouse); a.set_xlabel('window_id'); a.set_ylabel('Shapley (nats/trial)')
            a.legend(fontsize=7, frameon=False)
        plots.save(fig, folder/'05_trajectories', pdf)
        # 6. Separability.
        fig, ax = plots.shell('Are the history components distinguishable? Prior correlations on the held-out session', 1, 3, size=(20, 6.5),
                              note='Pearson r between component priors rho_k(t) on the held-out session. |r| near 1 means the components are confusable.')
        for a, col in zip(ax[0], ['r_action_wsls', 'r_action_dynamic', 'r_wsls_dynamic']):
            a.hist(m[col].dropna(), bins=np.linspace(-1, 1, 41), color='.45'); a.set_title(col.replace('r_', '').replace('_', ' vs '))
            a.set_xlabel('r'); a.set_ylabel('Sessions')
        plots.save(fig, folder/'06_separability', pdf)
        # 7. Behavioural signatures.
        fig, ax = plots.shell('Behavioural signatures by label (not used for labelling)', 1, 5, size=(26, 6.5),
                              note='Per-session values; valid non-warm-up choices. Same sessions as the labels: descriptive only.')
        sg = sig.merge(labels[['subject', 'session_id', 'history_group']], on=['subject', 'session_id'])
        present = [g for g in names + ['Uncertain'] if g in set(sg.history_group)]
        for a, (col, title) in zip(ax[0], [('p_stay', 'P(repeat)'), ('p_stay_after_win', 'P(repeat | previous correct)'),
                                           ('p_stay_after_loss', 'P(repeat | previous error)'), ('wsls_index', 'Win-stay minus lose-stay'),
                                           ('block_bias_late_minus_early', 'Block bias: late (>=20) minus early (<=8)')]):
            vals = [sg.loc[sg.history_group.eq(g), col].dropna() for g in present]
            a.boxplot(vals, tick_labels=[g.replace('-', '-\n') for g in present])
            a.set_title(title, fontsize=10)
        plots.save(fig, folder/'07_behavioural_signatures', pdf)
        # 8. Regime x composition.
        if regime is not None:
            fig, ax = plots.shell('Sensory/action regime (rule-based taxonomy) x history composition', 1, 1, size=(12, 6.5),
                                  note='Regime labels from session_strategy_taxonomy/m5_unique_contribution_rule_based (refit unique gains).')
            t = pd.crosstab(labels.merge(regime, on=['subject', 'session_id']).regime, labels.merge(regime, on=['subject', 'session_id']).history_group)
            plots.matrix(ax[0, 0], t, t.columns, t.index, 'Sessions', 0, None, 'Blues', '.0f', annotate=True)
            plots.save(fig, folder/'08_regime_by_composition', pdf)
    return 8 if regime is not None else 7


def write_readme(out, labels, rule, names, split, n_substituted):
    counts = labels.history_group.value_counts()
    kap, ag, n = T.kappa(split.label_odd, split.label_even)
    support = {k: int(labels[f'supported_{k}'].sum()) for k in core.COMPONENTS}
    (out/'README.md').write_text(f"""# M5 joint-model history composition (rule-based)

Run from the repository root with `python -B -m post_analysis.m5_history_composition`.

Question: can held-out sessions be separated by which history strategy (action history, WSLS/feedback
history, dynamic context, or a mix) the fitted joint M5 relies on? The score is each strategy's NLL
contribution inside the joint model: the frozen fitted joint M5 is re-evaluated on each held-out session
for all 8 on/off combinations of its history components, rho_S = 0.5 + sum_{{k in S}} w_k (rho_k - 0.5).
The full combination reproduces the saved M5 predictions exactly (checked for every window). No refitting.

Scores per session (nats/trial): total history H, last-in(k), Shapley(k) (adds to H), fitted weights,
in-sample Shapley on the training sessions (diagnostic), prior correlations (separability).
Tests: moving-block bootstrap on the original timeline (L={rule.block_length}, final block truncated, B={rule.replicates:,},
seed from the session id), Holm across the three Shapley tests within a session, alpha {rule.alpha}.
Labels: No-history (H not significant); component supported if Holm-significant and Shapley >= {rule.floor};
dominant if supported and >= {rule.dominance:.0%} of positive Shapley; Mixed-history if >= 2 supported, none dominant; else Uncertain.

Result: {', '.join(f'{g} {counts.get(g, 0)}' for g in T.GROUPS.values())}.
Supported components: action {support['action']}, WSLS {support['wsls']}, dynamic {support['dynamic']}.
Split-half (point estimates) agreement {ag:.2f}, kappa {kap:.2f}.
Report groups: {', '.join(f'C{i} {g}' for i, g in enumerate(names, 1))}; Uncertain sessions are excluded from behaviour pages.
{n_substituted} MC08 windows were fitted under an earlier, since-edited version of the base M5 config; their model settings
match the current config exactly and every window's predictions are reproduced to 1e-10 (`07_audit/coalition_window_info.csv`).

- `01_inputs`: per-trial coalition losses, window info (weights, correlations, in-sample Shapley), refit gains.
- `02_session_tests`: per session x score estimate, bootstrap SE, one-sided bound, p (L = 5/10/20/40), cohort BH annotation.
- `03_labels`: `session_history_labels.csv`, threshold grid, split-half. `session_groups.csv` at the top level.
- `04_composition_report/composition_report.pdf` (9 pages, same structure as the strategy report) and `sequence_performance/`.
- `05_group_tables`: plotted behavioural numbers and signatures. `06_composition_figures/composition_overview.pdf`.
- `07_audit`: input audits and source hashes. `10_block_age_and_sequences`: block-age and sequence report for the groups.

Interpretation limits: frozen contributions measure reliance of the fitted model, not proof of a mechanism; a component with
zero fitted weight gets exactly zero credit (WSLS weight is 0 in most sessions); M5 WSLS is a category-feedback history.
Simulation-based recovery (does the rule detect known WSLS/dynamic sessions?) is not part of this run. PDF only.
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
        parser.error(f'Another run may be in progress: {lock}')
    try:
        stage = Path(tempfile.mkdtemp(prefix=out.name + '.staging_', dir=out.parent))
        print('STAGING', stage, flush=True)
        for folder in FOLDERS:
            (stage/folder).mkdir()
        code = {str(p.resolve()): data.sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
        with threadpool_limits(limits=1):
            raw, refit_gains, trials, pred_audit, paired_audit, paired, sources = data.collect(args.results_root)
            trials, rt_audit, raw_sources = data.raw_behavior(trials, args.raw_root)
            sources.update(raw_sources)
            losses, info, csources = coalitions.collect(args.results_root)
            sources.update(csources)
            print('Loaded', len(raw), 'sessions', flush=True)
            labels, tests = T.classify(losses, rule)
            labels = raw[data.IDS].merge(labels, on=['subject', 'window_id', 'session_id'], how='left', validate='one_to_one')
            if labels.history_label.isna().any():
                raise ValueError('Session without history label')
            grid, split = T.threshold_grid(labels, rule), T.split_half(losses, rule)
            labels = labels.merge(split, on=['subject', 'session_id'], validate='one_to_one')
            print('Labels:', labels.history_group.value_counts().to_dict(), flush=True)
            # Report groups: present labels in fixed order, Uncertain excluded, compact numbering.
            names = [T.GROUPS[c] for c in (1, 2, 3, 4, 5) if labels.history_label.eq(c).any()]
            if not names:
                raise ValueError('No reportable group')
            code_to_group = {c: names.index(T.GROUPS[c]) + 1 for c in (1, 2, 3, 4, 5) if T.GROUPS[c] in names}
            labels['cluster_label'] = labels.history_label.map(code_to_group).fillna(0).astype(int)
            note = ', '.join(f'C{i} {n}' for i, n in enumerate(names, 1)) + '; Uncertain excluded.'
            plots.TITLE = 'History composition (' + ' | '.join(f'C{i} {n}' for i, n in enumerate(names, 1)) + ')'
            plots.GROUP_NOTE = note
            fig_block_age_report.GROUP_NOTE = note
            # Exports.
            losses.to_csv(stage/'01_inputs/coalition_trial_losses.csv', index=False)
            info.to_csv(stage/'01_inputs/window_weights_correlations_in_sample.csv', index=False)
            refit = pd.concat([raw[data.IDS], pd.DataFrame(refit_gains, columns=core.REFIT_FEATURES)], axis=1)
            refit.to_csv(stage/'01_inputs/refit_unique_gains.csv', index=False)
            tests.to_csv(stage/'02_session_tests/score_tests.csv', index=False)
            json_write(stage/'02_session_tests/rule.json', T.rule_dict(rule))
            labels.to_csv(stage/'03_labels/session_history_labels.csv', index=False)
            grid.to_csv(stage/'03_labels/threshold_sensitivity.csv', index=False)
            ll = labels[data.IDS + ['cluster_label', 'history_group']].assign(K=len(names))
            ll.to_csv(stage/'session_groups.csv', index=False)
            for name, frame in [('prediction_input_audit', pred_audit), ('paired_test_trial_audit', paired_audit),
                                ('reaction_time_input_audit', rt_audit), ('coalition_window_info', info)]:
                frame.to_csv(stage/f'07_audit/{name}.csv', index=False)
            trials.to_csv(stage/'07_audit/reaction_time_trials.csv', index=False)
            # Report.
            scores = labels[list(core.FEATURES)].to_numpy(float)
            observed = behavior.interpretation_metrics(trials)
            observed.to_csv(stage/'05_group_tables/observed_session_metrics.csv', index=False)
            report(raw, scores, Display(labels), ll, trials, observed, rule, names, stage)
            sig = signatures(trials); sig.to_csv(stage/'05_group_tables/behavioural_signatures.csv', index=False)
            regime = None
            if (TAXONOMY/'session_groups.csv').is_file():
                regime = pd.read_csv(TAXONOMY/'session_groups.csv')[['subject', 'session_id', 'group']].rename(columns={'group': 'regime'})
                sources[str((TAXONOMY/'session_groups.csv').resolve())] = data.sha(TAXONOMY/'session_groups.csv')
            n_pages = composition_figures(labels, info, refit, sig, regime, grid, split, rule, names, stage)
            block_age.run(trials, ll, stage, args.block_bootstrap, args.scan_bootstrap, len(names))
            write_readme(stage, labels, rule, names, split, int(info.registry_substituted.sum()))
        stray = [str(p) for p in stage.rglob('*') if p.suffix.lower() in {'.png', '.svg'}]
        if stray:
            raise RuntimeError(f'PNG/SVG produced: {stray[:5]}')
        pages = {str(p.relative_to(stage)): len(PdfReader(p).pages) for p in sorted(stage.rglob('*.pdf'))}
        for name, count in {'04_composition_report/composition_report.pdf': 9, '06_composition_figures/composition_overview.pdf': n_pages,
                            '10_block_age_and_sequences/block_age_and_sequence_report.pdf': 10 + len(names)}.items():
            if pages.get(name) != count:
                raise RuntimeError(f'{name}: expected {count} pages, found {pages.get(name)}')
        sources.update(code)
        changed = [p for p, h in sources.items() if data.sha(p) != h]
        if changed:
            raise RuntimeError(f'Inputs or code changed during the run: {changed[:5]}')
        json_write(stage/'07_audit/source_manifest.json', [dict(path=p, sha256=h) for p, h in sorted(sources.items())])
        json_write(stage/'completion.json', dict(complete=True, n_sessions=len(labels), labels=labels.history_group.value_counts().to_dict(),
                   report_groups=names, rule=T.rule_dict(rule), pdf_pages=pages,
                   versions=dict(numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__)))
        stage.rename(out)
        print('PUBLISHED', out, flush=True)
    except BaseException:
        if 'stage' in locals():
            print('Incomplete staging retained for diagnosis:', stage, flush=True)
        raise
    finally:
        lock.rmdir()
