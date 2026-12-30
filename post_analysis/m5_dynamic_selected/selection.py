"""Session selection by the unique M5 dynamic-context contribution.

Every rule requires an active dynamic component (fitted weight_dynamic > ACTIVE)
and uses the held-out TEST session of each window. Validation values are annotations only.

Groups shown in every figure (cluster_label of the reused renderers):
  1 = D   selected by the variant
  2 = A0  active dynamic component, not selected
  3 = I   inactive dynamic component (weight_dynamic <= ACTIVE); the same 32 sessions in every variant
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from post_analysis.m5_raw_kmeans import core, data, plots
from . import naming

FULL = core.FULL                                   # A: full M5
NO_SENSORY = core.REDUCED[0]                       # F: sensory removed
NO_DYNAMIC = core.REDUCED[3]                       # B: dynamic context removed
assert NO_DYNAMIC == 'M5_joint_wslsHist_action_hist' and NO_SENSORY == 'M5_pure_joint_dynamic_wslsHist_action_hist'
ACTIVE = 1e-3          # weight_dynamic above this = active dynamic component
SENSORY_FLOOR = 1e-3   # denominator floor for the dynamic/sensory ratio (nats/trial)
SEED = 20261126
BOOTSTRAP_DRAWS = 50_000
GROUPS = {1: 'D', 2: 'A0', 3: 'I'}
GROUP_TEXT = {1: 'D = selected', 2: 'A0 = active dynamic, not selected', 3: 'I = inactive dynamic (weight <= 0.001)'}

# (id, kind, threshold, description); ordered lenient -> strict within each axis.
VARIANTS = [
    ('A1', 'absolute', 0.0, 'test-session dynamic gain > 0'),
    ('A2', 'absolute', 0.001, 'test-session dynamic gain > 0.001 nats/trial'),
    ('A3', 'absolute', 0.002, 'test-session dynamic gain > 0.002 nats/trial'),
    ('A4', 'absolute', 0.005, 'test-session dynamic gain > 0.005 nats/trial'),
    ('R1', 'ratio', 0.01, 'test-session dynamic gain > 0 and dynamic/sensory >= 0.01'),
    ('R2', 'ratio', 0.02, 'test-session dynamic gain > 0 and dynamic/sensory >= 0.02'),
    ('R3', 'ratio', 0.05, 'test-session dynamic gain > 0 and dynamic/sensory >= 0.05'),
    ('T', 'test', 0.005, 'EXPLORATORY: test-session dynamic gain > 0.005 (selected on the plotted trials)'),
]
VARIANT_IDS = [v[0] for v in VARIANTS]
DESCRIPTION = {v[0]: v[3] for v in VARIANTS}
M2_DYNAMIC, M2_STATIC = 'M2_dynamic_block_length_v1', 'M2_hmm_static_v1'


def block_bootstrap(paired, draws=BOOTSTRAP_DRAWS, seed=SEED):
    """Per session: resample whole blocks; statistic = sum of block loss differences / sum of trials."""
    rows = []
    rng = np.random.default_rng(seed)
    common = paired[paired.common_evaluated.astype(bool)]
    for (subject, session), g in common.groupby(['subject', 'session_id'], sort=True):
        blocks = g.groupby('block_index').dynamic_context_total.agg(['sum', 'size'])
        sums, counts = blocks['sum'].to_numpy(), blocks['size'].to_numpy()
        ix = rng.integers(0, len(sums), size=(draws, len(sums)))
        stat = sums[ix].sum(axis=1) / counts[ix].sum(axis=1)
        rows.append(dict(subject=subject, session_id=session, test_n_blocks=len(sums), test_n_trials=int(counts.sum()),
                         test_dynamic_gain_check=sums.sum() / counts.sum(),
                         test_boot_lo95=np.quantile(stat, .025), test_boot_hi95=np.quantile(stat, .975),
                         test_boot_fraction_le0=float(np.mean(stat <= 0))))
    return pd.DataFrame(rows)


def _test_nll(model, subject, results_root, sources):
    """Mean test NLL per test session from the M2 sliding-window outputs (files registered in sources)."""
    out = {}
    for d in sorted((Path(results_root) / model / subject / 'full_session_matched_v1').glob('window_*')):
        manifest, perf = d / 'window_manifest.json', d / 'split_and_session_metrics.csv'
        if not manifest.exists() or not perf.exists():
            continue
        for f in (manifest, perf):
            sources[str(f.resolve())] = data.sha(f)
        m = json.loads(manifest.read_text())
        p = pd.read_csv(perf)
        p = p[p.split_role.eq('test') & p.session_id.eq(m['test_session_id'])]
        if len(p) != 1:
            raise ValueError(f'Unexpected test summary in {d}')
        out[m['test_session_id']] = (float(p.mean_nll.iloc[0]), int(p.valid_trial_count.iloc[0]))
    return out


def m2_gain(raw, results_root, sources):
    rows = []
    for subject in data.COUNTS:
        dyn, sta = _test_nll(M2_DYNAMIC, subject, results_root, sources), _test_nll(M2_STATIC, subject, results_root, sources)
        for session in raw.loc[raw.subject.eq(subject), 'session_id']:
            if session in dyn and session in sta:
                if dyn[session][1] != sta[session][1]:
                    raise ValueError(f'M2 static/dynamic evaluated different trial counts: {session}')
                rows.append(dict(subject=subject, session_id=session, m2_static_minus_dynamic_test=sta[session][0] - dyn[session][0]))
    return pd.DataFrame(rows)


def session_table(raw, paired, results_root, sources):
    t = raw[data.IDS].copy()
    t['weight_dynamic'] = raw[f'param__{FULL}__weight_dynamic']
    t['active_dynamic'] = t.weight_dynamic > ACTIVE
    t['val_dynamic_gain'] = raw[f'validation_nll__{NO_DYNAMIC}'] - raw[f'validation_nll__{FULL}']
    t['val_sensory_gain'] = raw[f'validation_nll__{NO_SENSORY}'] - raw[f'validation_nll__{FULL}']
    t['val_ratio_dynamic_to_sensory'] = t.val_dynamic_gain / t.val_sensory_gain.clip(lower=SENSORY_FLOOR)
    t['test_dynamic_gain'] = raw['dynamic_context_total']
    t['test_sensory_gain'] = raw['sensory']
    t['test_ratio_dynamic_to_sensory'] = t.test_dynamic_gain / t.test_sensory_gain.clip(lower=SENSORY_FLOOR)
    t['converged_full'] = raw[f'converged__{FULL}'].astype(bool)
    t['converged_no_dynamic'] = raw[f'converged__{NO_DYNAMIC}'].astype(bool)
    t['converged_both'] = t.converged_full & t.converged_no_dynamic
    boot = block_bootstrap(paired)
    t = t.merge(boot, on=['subject', 'session_id'], validate='one_to_one')
    np.testing.assert_allclose(t.test_dynamic_gain_check, t.test_dynamic_gain, atol=1e-12, rtol=0)
    t = t.drop(columns='test_dynamic_gain_check')
    t = t.merge(m2_gain(raw, results_root, sources), on=['subject', 'session_id'], how='left', validate='one_to_one')
    return assign_groups(t)


def assign_groups(t):
    """Assign the unchanged thresholds using only paired held-out test gains."""
    for vid, kind, th, _ in VARIANTS:
        if kind == 'absolute':
            sel = t.active_dynamic & (t.test_dynamic_gain > th)
        elif kind == 'ratio':
            sel = t.active_dynamic & (t.test_dynamic_gain > 0) & (t.test_ratio_dynamic_to_sensory >= th)
        else:
            sel = t.active_dynamic & (t.test_dynamic_gain > th)
        t[f'selected_{vid}'] = sel
        t[f'group_{vid}'] = np.where(sel, 1, np.where(t.active_dynamic, 2, 3))
    return t


def counts(t):
    rows = []
    for vid in VARIANT_IDS:
        for g, name in GROUPS.items():
            m = t[f'group_{vid}'].eq(g)
            row = dict(variant=vid, group=name, n_sessions=int(m.sum()), rule=DESCRIPTION[vid])
            row.update({s: int((m & t.subject.eq(s)).sum()) for s in data.COUNTS})
            row.update(n_converged_both=int((m & t.converged_both).sum()),
                       median_test_dynamic_gain=t.loc[m, 'test_dynamic_gain'].median(),
                       median_test_sensory_gain=t.loc[m, 'test_sensory_gain'].median(),
                       median_val_dynamic_gain=t.loc[m, 'val_dynamic_gain'].median(),
                       median_m2_static_minus_dynamic=t.loc[m, 'm2_static_minus_dynamic_test'].median())
            rows.append(row)
    return pd.DataFrame(rows)


def figures(t, out):
    mice = list(data.COUNTS)
    with PdfPages(out / 'selection_overview.pdf') as pdf:
        fig, axes = plots.shell('Held-out test evidence used for dynamic-context session selection', 1, 2, size=(18, 7.5),
                                note='Each point is a held-out session. Grey = inactive dynamic component (weight <= 0.001). '
                                     'Lines: absolute gain thresholds (horizontal) and dynamic/sensory ratio thresholds (rays).')
        ax = axes[0, 0]
        act = t.active_dynamic
        ax.scatter(t.loc[~act, 'test_sensory_gain'], t.loc[~act, 'test_dynamic_gain'], c='.7', s=22, label='inactive (I)')
        for s, mk in plots.MOUSE_MARKERS.items():
            m = act & t.subject.eq(s)
            ax.scatter(t.loc[m, 'test_sensory_gain'], t.loc[m, 'test_dynamic_gain'], marker=mk, s=30, label=f'{s} (active)')
        xs = np.linspace(0, t.test_sensory_gain.max() * 1.05, 50)
        for vid, kind, th, _ in VARIANTS:
            if kind == 'absolute':
                ax.axhline(th, color='.35', lw=.8, ls=':'); ax.text(xs[-1], th, f' gain > {th:g}', va='bottom', fontsize=8)
            elif kind == 'ratio':
                ax.plot(xs, th * np.maximum(xs, SENSORY_FLOOR), color='#AA3377', lw=.8, ls='--'); ax.text(xs[-1], th * xs[-1], f' ratio >= {100*th:g}%', fontsize=8, color='#AA3377')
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
        mat = np.array([order[f'group_{v}'].to_numpy() for v in VARIANT_IDS])
        cmap = matplotlib.colors.ListedColormap(plots.COLORS[:3])
        ax.imshow(mat, aspect='auto', cmap=cmap, vmin=.5, vmax=3.5, interpolation='nearest')
        ax.set_yticks(range(len(VARIANT_IDS)), [f'{naming.TICKS[v]}  (n={int(order[f"selected_{v}"].sum())})' for v in VARIANT_IDS])
        edges = np.flatnonzero(order.subject.to_numpy()[1:] != order.subject.to_numpy()[:-1]) + .5
        for x in edges: ax.axvline(x, color='white', lw=3)
        starts = np.r_[0, edges + .5]; ends = np.r_[edges - .5, len(order) - 1]
        ax.set_xticks((starts + ends) / 2, mice); ax.tick_params(axis='x', length=0)
        ax.set_xlabel('Held-out sessions, chronological within each mouse')
        fig.suptitle('Group membership by variant (lenient -> strict within each axis)', x=.055, ha='left', fontsize=17, weight='bold')
        handles = [matplotlib.patches.Patch(color=plots.COLORS[g - 1], label=GROUP_TEXT[g]) for g in GROUPS]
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
            axes[0, 0].bar([naming.TICKS[v] for v in d.index], d[s], bottom=bottom, label=s, color=['#52677e', '#bf8f66', '#819c91', '#9a82ac'][i]); bottom += d[s].to_numpy()
        axes[0, 0].set_ylabel('Sessions in D'); axes[0, 0].legend(fontsize=9)
        med = c.pivot(index='variant', columns='group', values='median_test_sensory_gain').reindex(VARIANT_IDS)
        for g in ('D', 'A0', 'I'):
            axes[0, 1].plot([naming.TICKS[v] for v in med.index], med[g], 'o-', label=g, color=plots.COLORS[list(GROUPS.values()).index(g)])
        axes[0, 1].set_ylabel('Median test sensory gain (nats/trial)'); axes[0, 1].legend(); axes[0, 1].set_title('Sensory strength of each group')
        for axis in axes.flat: axis.tick_params(axis='x', labelrotation=35, labelsize=8)
        fig.subplots_adjust(bottom=.25)
        pdf.savefig(fig, facecolor='white'); plt.close(fig)


def run(raw, paired, out, results_root, sources):
    out.mkdir(parents=True, exist_ok=True)
    t = session_table(raw, paired, results_root, sources)
    t.to_csv(out / 'session_selection_table.csv', index=False)
    counts(t).to_csv(out / 'group_counts_by_variant.csv', index=False)
    (out / 'selection_rules.json').write_text(json.dumps(dict(
        active_dynamic=f'weight_dynamic > {ACTIVE}', sensory_floor=SENSORY_FLOOR,
        selection_split='test', validation_definition='Validation losses retained for reference only; not used for group membership',
        dynamic_gain='NLL(no dynamic, M5_joint_wslsHist_action_hist) - NLL(full M5)',
        sensory_gain='NLL(no sensory, M5_pure_joint_dynamic_wslsHist_action_hist) - NLL(full M5)',
        groups=GROUP_TEXT, variants={v: dict(kind=k, threshold=th, rule=d) for v, k, th, d in VARIANTS},
        bootstrap=dict(draws=BOOTSTRAP_DRAWS, seed=SEED, unit='whole blocks of common-evaluated test trials',
                       statistic='sum of block differences / sum of block trial counts', use='descriptive only'),
        m2_annotation='M2_hmm_static minus M2_dynamic mean test NLL on the full test session (sensory + block belief, no history); block-age specific',
    ), indent=2) + '\n')
    from . import relabel
    with relabel.groups(None):
        figures(t, out)
    return t
