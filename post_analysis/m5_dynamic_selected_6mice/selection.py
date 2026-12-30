"""Session table and D / A0 / I groups for the six mice, with the unchanged version3 rules
(post_analysis.m5_dynamic_selected.selection: VARIANTS, ACTIVE, SENSORY_FLOOR, assign_groups, block_bootstrap)."""
import json

import numpy as np
import pandas as pd

from post_analysis.m5_dynamic_selected import selection as v3
from post_analysis.m5_unit_l2_kmeans_five_features_6mice.data import COUNTS, IDS

FULL, NO_SENSORY, NO_DYNAMIC = v3.FULL, v3.NO_SENSORY, v3.NO_DYNAMIC


def session_table(raw, paired, results_root, sources):
    t = raw[IDS].copy()
    t['weight_dynamic'] = raw[f'param__{FULL}__weight_dynamic']
    t['active_dynamic'] = t.weight_dynamic > v3.ACTIVE
    t['val_dynamic_gain'] = raw[f'validation_nll__{NO_DYNAMIC}'] - raw[f'validation_nll__{FULL}']
    t['val_sensory_gain'] = raw[f'validation_nll__{NO_SENSORY}'] - raw[f'validation_nll__{FULL}']
    t['val_ratio_dynamic_to_sensory'] = t.val_dynamic_gain / t.val_sensory_gain.clip(lower=v3.SENSORY_FLOOR)
    t['test_dynamic_gain'] = raw['dynamic_context_total']
    t['test_sensory_gain'] = raw['sensory']
    t['test_ratio_dynamic_to_sensory'] = t.test_dynamic_gain / t.test_sensory_gain.clip(lower=v3.SENSORY_FLOOR)
    t['converged_full'] = raw[f'converged__{FULL}'].astype(bool)
    t['converged_no_dynamic'] = raw[f'converged__{NO_DYNAMIC}'].astype(bool)
    t['converged_both'] = t.converged_full & t.converged_no_dynamic
    boot = v3.block_bootstrap(paired)
    t = t.merge(boot, on=['subject', 'session_id'], validate='one_to_one')
    np.testing.assert_allclose(t.test_dynamic_gain_check, t.test_dynamic_gain, atol=1e-12, rtol=0)
    t = t.drop(columns='test_dynamic_gain_check')
    m2 = []
    for subject in COUNTS:
        dyn = v3._test_nll(v3.M2_DYNAMIC, subject, results_root, sources)
        sta = v3._test_nll(v3.M2_STATIC, subject, results_root, sources)
        for session in raw.loc[raw.subject.eq(subject), 'session_id']:
            if session in dyn and session in sta and dyn[session][1] == sta[session][1]:
                m2.append(dict(subject=subject, session_id=session, m2_static_minus_dynamic_test=sta[session][0] - dyn[session][0]))
    m2 = pd.DataFrame(m2, columns=['subject', 'session_id', 'm2_static_minus_dynamic_test'])
    t = t.merge(m2, on=['subject', 'session_id'], how='left', validate='one_to_one')
    if not t[IDS].equals(raw[IDS]):
        raise RuntimeError('Session table rows differ from the input order')
    return v3.assign_groups(t)


def counts(t):
    rows = []
    for vid in v3.VARIANT_IDS:
        for g, name in v3.GROUPS.items():
            m = t[f'group_{vid}'].eq(g)
            row = dict(variant=vid, group=name, n_sessions=int(m.sum()), rule=v3.DESCRIPTION[vid])
            row.update({s: int((m & t.subject.eq(s)).sum()) for s in COUNTS})
            row.update(n_converged_both=int((m & t.converged_both).sum()),
                       median_test_dynamic_gain=t.loc[m, 'test_dynamic_gain'].median(),
                       median_test_sensory_gain=t.loc[m, 'test_sensory_gain'].median(),
                       median_val_dynamic_gain=t.loc[m, 'val_dynamic_gain'].median(),
                       median_m2_static_minus_dynamic=t.loc[m, 'm2_static_minus_dynamic_test'].median())
            rows.append(row)
    return pd.DataFrame(rows)


def version3_check(t, version3_table):
    """The 128 version3 sessions must keep exactly their version3 group in every variant."""
    from post_analysis.m5_dynamic_selected import naming
    old = pd.read_csv(version3_table)
    merged = old.merge(t, on=['subject', 'session_id'], suffixes=('_v3', ''), validate='one_to_one')
    if len(merged) != len(old):
        raise RuntimeError(f'Only {len(merged)} of {len(old)} version3 sessions found')
    rows = []
    for vid in v3.VARIANT_IDS:
        a, b = naming.group_codes(merged[f'group_{vid}_v3']), merged[f'group_{vid}'].astype(int)
        rows.append(dict(variant=vid, sessions=len(merged), differing=int((a != b).sum())))
    check = pd.DataFrame(rows)
    if check.differing.any():
        raise RuntimeError(f'Groups differ from version3 on the version3 sessions:\n{check}')
    return check


def rules_json():
    return json.dumps(dict(
        active_dynamic=f'weight_dynamic > {v3.ACTIVE}', sensory_floor=v3.SENSORY_FLOOR, selection_split='test',
        validation_definition='Validation losses retained for reference only; not used for group membership',
        dynamic_gain='NLL(no dynamic, M5_joint_wslsHist_action_hist) - NLL(full M5)',
        sensory_gain='NLL(no sensory, M5_pure_joint_dynamic_wslsHist_action_hist) - NLL(full M5)',
        groups=v3.GROUP_TEXT, variants={v: dict(kind=k, threshold=th, rule=d) for v, k, th, d in v3.VARIANTS},
        cohort=COUNTS, source='version3 rules (post_analysis.m5_dynamic_selected.selection), unchanged',
        bootstrap=dict(draws=v3.BOOTSTRAP_DRAWS, seed=v3.SEED, unit='whole blocks of common-evaluated test trials',
                       statistic='sum of block differences / sum of block trial counts', use='descriptive only'),
        m2_annotation='M2_hmm_static minus M2_dynamic mean test NLL on the full test session; blank where not fitted'),
        indent=2) + '\n'


# ---------------------------------------------------------------- overview figure (version3 layout, six mice)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from post_analysis.cluster_report_pages.pages import ALL_MOUSE_COLORS, ALL_MOUSE_MARKERS
from post_analysis.m5_dynamic_selected import naming
from post_analysis.m5_raw_kmeans import plots
MARKERS = {m: ALL_MOUSE_MARKERS[m] for m in COUNTS}


def figures(t, out):
    """Copy of m5_dynamic_selected.selection.figures for six mice (markers/colours from cluster_report_pages.pages)."""
    mice = list(COUNTS)
    with PdfPages(out / 'selection_overview.pdf') as pdf:
        fig, axes = plots.shell('Held-out test evidence used for dynamic-context session selection', 1, 2, size=(18, 7.5),
                                note='Each point is a held-out session. Grey = inactive dynamic component (weight <= 0.001). '
                                     'Lines: absolute gain thresholds (horizontal) and dynamic/sensory ratio thresholds (rays).')
        ax = axes[0, 0]
        act = t.active_dynamic
        ax.scatter(t.loc[~act, 'test_sensory_gain'], t.loc[~act, 'test_dynamic_gain'], c='.7', s=22, label='inactive (I)')
        for s, mk in MARKERS.items():
            m = act & t.subject.eq(s)
            ax.scatter(t.loc[m, 'test_sensory_gain'], t.loc[m, 'test_dynamic_gain'], marker=mk, s=30, label=f'{s} (active)')
        xs = np.linspace(0, t.test_sensory_gain.max() * 1.05, 50)
        for vid, kind, th, _ in v3.VARIANTS:
            if kind == 'absolute':
                ax.axhline(th, color='.35', lw=.8, ls=':'); ax.text(xs[-1], th, f' gain > {th:g}', va='bottom', fontsize=8)
            elif kind == 'ratio':
                ax.plot(xs, th * np.maximum(xs, v3.SENSORY_FLOOR), color='#AA3377', lw=.8, ls='--'); ax.text(xs[-1], th * xs[-1], f' ratio >= {100*th:g}%', fontsize=8, color='#AA3377')
        ax.set_xlabel('Held-out test sensory gain (nats/trial)'); ax.set_ylabel('Held-out test dynamic gain (nats/trial)'); ax.legend(fontsize=8)
        ax.set_title('Selection space (held-out test sessions)')
        ax = axes[0, 1]
        ax.vlines(t.test_rank, t.test_boot_lo95, t.test_boot_hi95, color='.8', lw=.8, zorder=1)
        ax.scatter(t.test_rank, t.test_dynamic_gain, c=np.where(act, '#4477AA', '.6'), s=22, zorder=2)
        ax.axhline(0, color='.5', lw=.7); ax.axvline(0, color='.5', lw=.7)
        ax.set_xlabel('Held-out test session chronological rank'); ax.set_ylabel('Test dynamic gain (plotted session), 95% block bootstrap')
        ax.set_title('Test-session gain with 95% block-bootstrap intervals')
        plots.footer(fig, 'Selection and display use the same held-out test session; group contrasts are descriptive, not independent confirmation.\n'
                          'Test intervals: whole-block bootstrap of paired trial differences (50,000 draws, fixed seed); conditional on the fitted models.')
        pdf.savefig(fig, facecolor='white'); plt.close(fig)

        order = t.sort_values(['subject', 'test_rank']).reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(18, 6.5))
        mat = np.array([order[f'group_{v}'].to_numpy() for v in v3.VARIANT_IDS])
        cmap = matplotlib.colors.ListedColormap(plots.COLORS[:3])
        ax.imshow(mat, aspect='auto', cmap=cmap, vmin=.5, vmax=3.5, interpolation='nearest')
        ax.set_yticks(range(len(v3.VARIANT_IDS)), [f'{naming.TICKS[v]}  (n={int(order[f"selected_{v}"].sum())})' for v in v3.VARIANT_IDS])
        edges = np.flatnonzero(order.subject.to_numpy()[1:] != order.subject.to_numpy()[:-1]) + .5
        for x in edges: ax.axvline(x, color='white', lw=3)
        starts = np.r_[0, edges + .5]; ends = np.r_[edges - .5, len(order) - 1]
        ax.set_xticks((starts + ends) / 2, mice); ax.tick_params(axis='x', length=0)
        ax.set_xlabel('Held-out sessions, chronological within each mouse')
        fig.suptitle('Group membership by variant (lenient -> strict within each axis)', x=.055, ha='left', fontsize=17, weight='bold')
        handles = [matplotlib.patches.Patch(color=plots.COLORS[g - 1], label=v3.GROUP_TEXT[g]) for g in v3.GROUPS]
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .055), ncol=3, frameon=False)
        fig.text(.055, .015, 'Gain = held-out test dynamic-context gain (nats/trial); ratio = held-out test dynamic/sensory gain. '
                 '*Test gain selects on the plotted test trials (exploratory).', fontsize=9)
        fig.subplots_adjust(left=.23, right=.98, top=.88, bottom=.2)
        pdf.savefig(fig, facecolor='white'); plt.close(fig)

        c = counts(t)
        fig, axes = plots.shell('Sessions per mouse in D for each variant', 1, 2, size=(18, 6.5),
                                note='D support per mouse. Strict tiers rest on few sessions for some mice; panels report session and mouse support.')
        d = c[c.group.eq('D')].set_index('variant')[mice]
        bottom = np.zeros(len(d))
        for i, s in enumerate(mice):
            axes[0, 0].bar([naming.TICKS[v] for v in d.index], d[s], bottom=bottom, label=s, color=ALL_MOUSE_COLORS[i]); bottom += d[s].to_numpy()
        axes[0, 0].set_ylabel('Sessions in D'); axes[0, 0].legend(fontsize=9)
        med = c.pivot(index='variant', columns='group', values='median_test_sensory_gain').reindex(v3.VARIANT_IDS)
        for g in ('D', 'A0', 'I'):
            axes[0, 1].plot([naming.TICKS[v] for v in med.index], med[g], 'o-', label=g, color=plots.COLORS[list(v3.GROUPS.values()).index(g)])
        axes[0, 1].set_ylabel('Median test sensory gain (nats/trial)'); axes[0, 1].legend(); axes[0, 1].set_title('Sensory strength of each group')
        for axis in axes.flat: axis.tick_params(axis='x', labelrotation=35, labelsize=8)
        fig.subplots_adjust(bottom=.25)
        pdf.savefig(fig, facecolor='white'); plt.close(fig)
