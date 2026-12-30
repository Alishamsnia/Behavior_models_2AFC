"""Page 10: cross-cluster sequence dynamics in all biased blocks (the block-age report's
cross-cluster page), restricted to window centres every mouse reaches, plus a new C-C-R row.

Sequences (C = common stimulus, R = rare stimulus, the measured trial in [brackets]):
  row 1  C-C-[C]   P(correct) on the third common, split by the middle common's outcome
                   (rewarded / punished); and punished - rewarded.            (published "E")
  row 2  C-C-R-C   P(correct) on the common before the rare, the rare and the common after it;
                   and paired post - pre.                                      (published "F")
  row 3  C-C-[R]   NEW: P(correct) on a rare that follows two commons, split by the outcome of
                   the common just before it; and punished - rewarded.

Event rules are the published ones (m5_unit_l2_kmeans.sequences.collect): non-warm-up trials of
biased blocks, block starts moved back over rare trials that precede a formal switch, final
(incomplete) block excluded, 7-trial windows with step 3 (centre = start + 4), and the whole
sequence must lie inside the window. E and F are rebuilt here and must equal the published event
files row for row (cluster numbers excepted where a run renumbered its clusters).
"""
from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from post_analysis.zero_anchored_ward.behavior import adjusted_start
from .behavior_pages import COLORS
from .pages import INK, NOTE

KEYS = ['subject', 'session_id']
MAX_CENTER = 19            # every mouse has support up to here (YH24LG median block length 20)
CENTERS = list(range(4, MAX_CENTER + 1, 3))
MIN_EVENTS = 5
MARKERS = ['o', 's', 'D', '^', 'v']
COLUMNS = [*KEYS, 'cluster_label', 'block_id', 'sequence_id', 'block_context', 'anchor_position', 'train_start_position',
           'train_end_position', 'block_length', 'trace', 'performance', 'window_start', 'window_center']


def collect(tagged):
    """E (C-C-C), F (C-C-R-C) and G (C-C-R) window events."""
    rows = {'E': [], 'F': [], 'G': []}
    for key, full in tagged.groupby(KEYS, sort=False):
        g = full[full.warm_up.eq(0) & full.true_block.isin(['S', 'L'])].sort_values('source_trial_index').reset_index(drop=True)
        if not len(g):
            continue
        if not np.all(np.diff(g.source_trial_index) == 1):
            raise ValueError('Sequence timeline has gaps')
        block = g.true_block.to_numpy()
        rare = g.is_rare.to_numpy(bool)
        correct = g.correct.to_numpy(float)
        switches = np.flatnonzero(block[1:] != block[:-1]) + 1
        starts = [0] + [adjusted_start(rare, block, int(i)) for i in switches]
        if np.any(np.diff(starts) <= 0):
            raise ValueError('Adjusted complete blocks collapse')
        label = int(g.cluster_label.iloc[0])
        for number, (lo, hi) in enumerate(zip(starts[:-1], starts[1:])):
            def record(panel, anchor, train_start, train_end, trace, value):
                base = dict(subject=key[0], session_id=key[1], cluster_label=label, block_id=f'{key[0]}|{key[1]}|B{number}',
                            sequence_id=f'{key[0]}|{key[1]}|B{number}|{panel}{anchor - lo}',
                            block_context='Short block' if block[anchor] == 'S' else 'Long block',
                            anchor_position=anchor - lo, train_start_position=train_start - lo,
                            train_end_position=train_end - lo, block_length=hi - lo, trace=trace, performance=value)
                for start in range(0, hi - lo - 6, 3):
                    center = start + 4
                    if center > 25:
                        break
                    if train_start - lo >= start and train_end - lo < start + 7:
                        rows[panel].append(dict(**base, window_start=start, window_center=center))
            for target in range(lo + 2, hi):
                if np.isfinite(correct[target - 1:target + 1]).all() and not rare[target - 2:target].any():
                    trace = 'rewarded_common' if correct[target - 1] == 1 else 'punished_common'
                    if not rare[target]:
                        record('E', target, target - 2, target, trace, correct[target])
                    else:
                        record('G', target, target - 2, target, trace, correct[target])
            for anchor in range(lo + 2, hi - 1):
                if rare[anchor - 2:anchor + 2].tolist() == [False, False, True, False] and np.isfinite(correct[anchor - 1:anchor + 2]).all():
                    for trace, offset in [('pre', -1), ('rare', 0), ('post', 1)]:
                        record('F', anchor, anchor - 2, anchor + 1, trace, correct[anchor + offset])
    return {key: pd.DataFrame(value, columns=COLUMNS) for key, value in rows.items()}


def verify(events, folder):
    """E and F must equal the published event files (cluster numbering may differ)."""
    folder = Path(folder)
    checked = []
    for panel, name in (('E', 'common_outcome_window_events.csv'), ('F', 'rare_sequence_window_events.csv')):
        path = folder / name
        if not path.is_file():
            continue
        published = pd.read_csv(path)
        mine = events[panel]
        cols = [c for c in COLUMNS if c != 'cluster_label']
        a = mine[cols].sort_values(cols).reset_index(drop=True)
        b = published[cols].sort_values(cols).reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b, check_dtype=False)
        checked.append(panel)
    return checked


def summary(events):
    """All biased blocks, sessions pooled: per cluster / window / trace mean, event SEM, n."""
    rows = []
    for panel, frame in events.items():
        for (c, w, trace), e in frame.groupby(['cluster_label', 'window_center', 'trace']):
            rows.append(dict(panel=panel, cluster_label=c, window_center=w, trace=trace, mean=e.performance.mean(),
                             sem=e.performance.sem(), n=len(e), n_sessions=e.session_id.nunique(), n_subjects=e.subject.nunique()))
    return pd.DataFrame(rows)


def differences(events, s):
    rows = []
    for panel in ('E', 'G'):
        p = s[s.panel.eq(panel)].pivot_table(index=['cluster_label', 'window_center'], columns='trace', values=['mean', 'sem', 'n'])
        for (c, w), r in p.iterrows():
            if r.get(('n', 'punished_common'), 0) >= MIN_EVENTS and r.get(('n', 'rewarded_common'), 0) >= MIN_EVENTS:
                rows.append(dict(panel=panel, metric='punished_minus_rewarded', cluster_label=c, window_center=w,
                                 mean=r[('mean', 'punished_common')] - r[('mean', 'rewarded_common')],
                                 sem=np.hypot(r[('sem', 'punished_common')], r[('sem', 'rewarded_common')]),
                                 n=min(r[('n', 'punished_common')], r[('n', 'rewarded_common')])))
    f = events['F'].pivot_table(index=['cluster_label', 'window_center', 'sequence_id'], columns='trace', values='performance').reset_index()
    f['d'] = f['post'] - f['pre']
    for (c, w), h in f.groupby(['cluster_label', 'window_center']):
        if len(h) >= MIN_EVENTS:
            rows.append(dict(panel='F', metric='post_minus_pre', cluster_label=c, window_center=w, mean=h.d.mean(), sem=h.d.sem(), n=len(h)))
    return pd.DataFrame(rows)


def _panel(ax, frame, k, title, ylabel, zero=False):
    lo, hi = [], []
    for c in range(1, k + 1):
        e = frame[frame.cluster_label.eq(c) & frame.n.ge(MIN_EVENTS) & frame.window_center.le(MAX_CENTER)].sort_values('window_center')
        if e.empty:
            continue
        sem = e['sem'].fillna(0)
        ax.errorbar(e.window_center, e['mean'], yerr=sem, color=COLORS[c - 1], marker=MARKERS[c - 1], ms=6, lw=2, capsize=2.5,
                    elinewidth=1.2, label=f'C{c}')
        lo.append((e['mean'] - sem).min())
        hi.append((e['mean'] + sem).max())
    if lo:
        lo, hi = min(lo), max(hi)
        if zero:
            lo, hi = min(lo, 0), max(hi, 0)
        pad = max((hi - lo) * .12, .01)
        ax.set_ylim(lo - pad, hi + pad)
    if zero:
        ax.axhline(0, color='#8a969e', lw=1, ls='--')
    ax.set_xlim(CENTERS[0] - 1.5, CENTERS[-1] + 1.5)
    ax.set_xticks(CENTERS)
    ax.set_xlabel('7-trial window centre (trial in block)', fontsize=11.5)
    ax.set_ylabel(ylabel, fontsize=11.5)
    ax.set_title(title, loc='left', fontsize=12.5, weight='bold', color=INK, pad=10, linespacing=1.4)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=10.5)
    ax.grid(False)


ROWS = [
    ('C-C-C: common trial after a rewarded or punished common',
     [('E', 'rewarded_common', 'common → rewarded common → [common]', 'P(correct) on [common]', False),
      ('E', 'punished_common', 'common → punished common → [common]', 'P(correct) on [common]', False),
      ('E', 'punished_minus_rewarded', 'Punished − rewarded\n(effect of the middle outcome)', 'Difference in P(correct)', True)]),
    ('C-C-R-C: around a rare trial',
     [('F', 'pre', 'common → [common] → rare → common', 'P(correct) on [common before rare]', False),
      ('F', 'rare', 'common → common → [rare] → common', 'P(correct) on [rare]', False),
      ('F', 'post', 'common → common → rare → [common]', 'P(correct) on [common after rare]', False),
      ('F', 'post_minus_pre', 'Common after − common before\n(paired within each sequence)', 'Difference in P(correct)', True)]),
    ('C-C-R (new): rare trial after a rewarded or punished common',
     [('G', 'rewarded_common', 'common → rewarded common → [rare]', 'P(correct) on [rare]', False),
      ('G', 'punished_common', 'common → punished common → [rare]', 'P(correct) on [rare]', False),
      ('G', 'punished_minus_rewarded', 'Punished − rewarded\n(effect of the preceding outcome)', 'Difference in P(correct)', True)]),
]


def sequence_page(run, k, tagged, published_folder=None):
    events = collect(tagged)
    checked = verify(events, published_folder) if published_folder else []
    s = summary(events)
    d = differences(events, s)
    fig = plt.figure(figsize=(22, 17.5), facecolor='white')
    fig.text(.05, .965, f'{k} clusters: sequence dynamics across clusters, all biased blocks', fontsize=24, weight='bold', color=INK)
    fig.text(.05, .938, f'{run.method}  |  one line per cluster  |  [ ] = the trial whose correctness is plotted; C = common '
             'stimulus, R = rare stimulus; rewarded / punished = outcome of that common trial', fontsize=13, color=NOTE)
    width, height, left, gap = .19, .18, .06, .055
    tops = [.87, .595, .32]
    for r, (heading, panels) in enumerate(ROWS):
        fig.text(.05, tops[r] + .035, heading, fontsize=16, weight='bold', color=INK)
        for j, (panel, key, title, ylabel, zero) in enumerate(panels):
            ax = fig.add_axes([left + j * (width + gap), tops[r] - height, width, height])
            if key in ('punished_minus_rewarded', 'post_minus_pre'):
                frame = d[d.panel.eq(panel) & d.metric.eq(key)]
            else:
                frame = s[s.panel.eq(panel) & s.trace.eq(key)]
            _panel(ax, frame, k, title, ylabel, zero)
            if r == 0 and j == 0:
                handles, labels = ax.get_legend_handles_labels()
    n = run.labels[k]
    fig.legend(handles, [f'{l}  (n = {int(np.sum(n == int(l[1:])))} sessions)' for l in labels], loc='upper left',
               bbox_to_anchor=(left + 3 * (width + gap), tops[0] - .01), frameon=False, fontsize=13, title='Cluster',
               title_fontsize=13, alignment='left')
    note = (f'Pooled event mean +/- event SEM over all sessions of a cluster (mice pooled); differences: SE combines both traces, '
            f'post - pre is paired within each sequence. Windows with < {MIN_EVENTS} events are not drawn. Window centres '
            f'{CENTERS[0]}-{MAX_CENTER} only: every mouse reaches them (YH24LG blocks are ~20 trials, the other mice ~25).\n'
            'Complete adjusted blocks only, final block excluded; the whole sequence must lie inside the 7-trial window (step 3). '
            'Overlapping windows are dependent. Auto y range per panel; dashed line = no difference.')
    if checked:
        note += f'  Rows 1-2 events reproduce the published sequence files exactly ({", ".join(checked)}).'
    note = '\n'.join(textwrap.fill(line, 215) for line in note.split('\n'))
    fig.text(.05, .02, note, fontsize=11, color=NOTE, va='bottom', linespacing=1.6)
    tables = dict(page10_sequence_summary=s, page10_sequence_differences=d,
                  page10_ccr_events=events['G'])
    return fig, tables
