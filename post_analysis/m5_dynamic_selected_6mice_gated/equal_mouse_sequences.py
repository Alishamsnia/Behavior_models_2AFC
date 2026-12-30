"""Page 12: the page-10 sequence dynamics with every mouse weighted equally.

Events are those of page 10 (sequence_page.collect: C-C-[C], C-C-R-C, C-C-[R]; complete adjusted biased blocks,
7-trial windows, step 3). For each mouse, group and window centre the event mean is taken (>= MIN_EVENTS events of
that mouse); differences are formed within the mouse (punished - rewarded; post - pre paired within each sequence).
Plotted: the mean across mice +/- SEM across mice, only where >= MIN_MICE mice contribute. A mouse with many sessions
therefore counts once, not in proportion to its events.
"""
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from post_analysis.cluster_report_pages import sequence_page as sp
from post_analysis.zero_anchored_ward import behavior
from post_analysis.cluster_report_pages.behavior_pages import COLORS
from post_analysis.cluster_report_pages.pages import INK, NOTE

MIN_EVENTS = sp.MIN_EVENTS
MIN_MICE = 2


def per_mouse(events):
    rows = []
    for panel, frame in events.items():
        for (s, c, w, trace), e in frame.groupby(['subject', 'cluster_label', 'window_center', 'trace']):
            rows.append(dict(panel=panel, metric=trace, subject=s, cluster_label=c, window_center=w,
                             value=e.performance.mean(), n_events=len(e), n_sessions=e.session_id.nunique()))
    m = pd.DataFrame(rows)
    out = [m]
    for panel in ('E', 'G'):
        p = m[m.panel.eq(panel) & m.n_events.ge(MIN_EVENTS)].pivot_table(
            index=['subject', 'cluster_label', 'window_center'], columns='metric', values=['value', 'n_events'])
        if p.empty:
            continue
        p = p.dropna()
        out.append(pd.DataFrame(dict(panel=panel, metric='punished_minus_rewarded', value=p[('value', 'punished_common')] - p[('value', 'rewarded_common')],
                                     n_events=np.minimum(p[('n_events', 'punished_common')], p[('n_events', 'rewarded_common')]))).reset_index())
    f = events['F'].pivot_table(index=['subject', 'cluster_label', 'window_center', 'sequence_id'], columns='trace',
                                values='performance').reset_index()
    f['d'] = f['post'] - f['pre']
    g = f.groupby(['subject', 'cluster_label', 'window_center']).d.agg(['mean', 'size']).reset_index()
    out.append(g.rename(columns={'mean': 'value', 'size': 'n_events'}).assign(panel='F', metric='post_minus_pre'))
    m = pd.concat(out, ignore_index=True)
    return m[m.n_events.ge(MIN_EVENTS)].reset_index(drop=True)


def across_mice(m):
    rows = []
    for (panel, metric, c, w), g in m.groupby(['panel', 'metric', 'cluster_label', 'window_center']):
        rows.append(dict(panel=panel, metric=metric, cluster_label=c, window_center=w, mean=g.value.mean(),
                         sem=g.value.sem() if len(g) > 1 else np.nan, n_mice=len(g), mice=','.join(sorted(g.subject)),
                         n_events=int(g.n_events.sum())))
    return pd.DataFrame(rows)


def _panel(ax, frame, k, title, ylabel, zero):
    lo, hi = [], []
    for c in range(1, k + 1):
        e = frame[frame.cluster_label.eq(c) & frame.n_mice.ge(MIN_MICE) & frame.window_center.le(sp.MAX_CENTER)].sort_values('window_center')
        if e.empty:
            continue
        sem = e['sem'].fillna(0)
        ax.errorbar(e.window_center, e['mean'], yerr=sem, color=COLORS[c - 1], marker=sp.MARKERS[c - 1], ms=6, lw=2, capsize=2.5,
                    elinewidth=1.2, label=f'C{c}')
        for x, y, n in zip(e.window_center, e['mean'], e.n_mice):
            ax.annotate(str(n), (x, y), xytext=(4, 4), textcoords='offset points', fontsize=8, color=COLORS[c - 1])
        lo.append((e['mean'] - sem).min()); hi.append((e['mean'] + sem).max())
    if lo:
        lo, hi = min(lo), max(hi)
        if zero:
            lo, hi = min(lo, 0), max(hi, 0)
        pad = max((hi - lo) * .12, .01)
        ax.set_ylim(lo - pad, hi + pad)
    if zero:
        ax.axhline(0, color='#8a969e', lw=1, ls='--')
    ax.set_xlim(sp.CENTERS[0] - 1.5, sp.CENTERS[-1] + 1.5)
    ax.set_xticks(sp.CENTERS)
    ax.set_xlabel('7-trial window centre (trial in block)', fontsize=11.5)
    ax.set_ylabel(ylabel, fontsize=11.5)
    ax.set_title(title, loc='left', fontsize=12.5, weight='bold', color=INK, pad=10, linespacing=1.4)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=10.5)


def equal_mouse_page(run, k):
    tagged = behavior.attach(run.trials, run.frame(k))
    m = per_mouse(sp.collect(tagged))
    s = across_mice(m)
    lab = run.labels[k]
    fig = plt.figure(figsize=(22, 17.5), facecolor='white')
    fig.text(.05, .965, f'{k} clusters: sequence dynamics with every mouse weighted equally', fontsize=24, weight='bold', color=INK)
    fig.text(.05, .938, f'{run.method}  |  mean across mice +/- SEM across mice  |  small numbers = mice contributing  |  '
             '[ ] = the trial whose correctness is plotted; C = common, R = rare stimulus', fontsize=13, color=NOTE)
    width, height, left, gap = .19, .18, .06, .055
    tops = [.87, .595, .32]
    handles, labels = [], []
    for r, (heading, panels) in enumerate(sp.ROWS):
        fig.text(.05, tops[r] + .035, heading, fontsize=16, weight='bold', color=INK)
        for j, (panel, key, title, ylabel, zero) in enumerate(panels):
            ax = fig.add_axes([left + j * (width + gap), tops[r] - height, width, height])
            _panel(ax, s[s.panel.eq(panel) & s.metric.eq(key)], k, title, ylabel, zero)
            h, l = ax.get_legend_handles_labels()
            for hh, ll in zip(h, l):
                if ll not in labels:
                    handles.append(hh); labels.append(ll)
    order = np.argsort(labels)
    handles, labels = [handles[i] for i in order], [labels[i] for i in order]
    mice = {c: run.raw.subject[lab == c].nunique() for c in range(1, k + 1)}
    fig.legend(handles, [f'{l}\n(n = {int(np.sum(lab == int(l[1:])))} sessions, {mice[int(l[1:])]} mice)' for l in labels],
               loc='upper left', bbox_to_anchor=(left + 3 * (width + gap), tops[0] - .01), frameon=False, fontsize=13,
               title='Cluster', title_fontsize=13, alignment='left')
    note = (f'Each mouse contributes one value per group and window: the mean of its events (>= {MIN_EVENTS} events); differences are '
            f'formed within the mouse (post - pre paired within each sequence). Points need >= {MIN_MICE} mice; error bars = SEM across '
            f'mice. Window centres {sp.CENTERS[0]}-{sp.MAX_CENTER}. Same events as page 10 (opto-stimulated trials masked).\n'
            'Page 10 pools events, so a mouse with many sessions dominates; this page removes that weighting. Few mice per point: descriptive only.')
    note = '\n'.join(textwrap.fill(line, 215) for line in note.split('\n'))
    fig.text(.05, .02, note, fontsize=11, color=NOTE, va='bottom', linespacing=1.6)
    return fig, dict(page12_equal_mouse_sequence_summary=s, page12_per_mouse_sequence_values=m)
