"""Page 11 (strategy): distribution of each strategy (cluster) across chronologically ordered sessions.

x = held-out session index within each mouse (1 = first test session; sorted by sliding-window id = date).
y = fraction of sessions in each cluster. One line per cluster.

Top: all mice pooled. At index i the fraction is (sessions at index i in cluster c) / (sessions at index i),
counting every session once (mice with more sessions contribute more; later indices hold fewer mice, shown
in the strip below). Markers: raw fraction at each index; line: centred window of 2*HALF+1 indices
(counts summed over the window, then divided).
Bottom: one panel per mouse, the same centred window over that mouse's sessions, plus a strip with the
cluster of every session. Nothing is refitted or reclustered.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .pages import INK, NOTE
from .strategy_page import _cluster_color, _cluster_name, chronology

HALF = 2                                   # centred window: 5 sessions


def _window_fraction(counts, totals, half=HALF):
    """counts: (n_index, n_codes) session counts; totals: (n_index,). Centred-window fraction."""
    kernel = np.ones(2 * half + 1)
    c = np.vstack([np.convolve(counts[:, j], kernel, mode='same') for j in range(counts.shape[1])]).T
    n = np.convolve(totals, kernel, mode='same')
    return np.divide(c, n[:, None], out=np.full(c.shape, np.nan), where=n[:, None] > 0), n


def _counts(t, lab, codes, index):
    labs = lab[t.row.to_numpy()]
    table = pd.crosstab(t.session_number, labs).reindex(index=index, columns=codes, fill_value=0)
    return table.to_numpy(float), table.sum(axis=1).to_numpy(float)


def _style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=10, colors=INK)


def strategy_distribution_page(run, k):
    t = chronology(run.raw)
    lab = run.labels[k]
    codes = sorted(set(range(1, k + 1)) | set(np.unique(lab)))
    mice = list(dict.fromkeys(t.subject))
    index = np.arange(1, int(t.session_number.max()) + 1)
    rows = []

    fig = plt.figure(figsize=(24, 21))
    fig.text(.04, .975, f'K={k}: distribution of each strategy (cluster) across chronologically ordered sessions',
             fontsize=19, weight='bold', color=INK, va='top')
    fig.text(.04, .952, f'{len(t)} held-out sessions, {len(mice)} mice  |  x = session index within mouse (chronological)  |  '
                        f'y = fraction of sessions in each cluster  |  lines: centred {2*HALF+1}-session window',
             fontsize=12, color=NOTE, va='top')

    # Pooled over mice.
    ax = fig.add_axes([.06, .66, .80, .26])
    counts, totals = _counts(t, lab, codes, index)
    raw = np.divide(counts, totals[:, None], out=np.full(counts.shape, np.nan), where=totals[:, None] > 0)
    smooth, n_window = _window_fraction(counts, totals)
    for j, c in enumerate(codes):
        ax.scatter(index, raw[:, j], s=14, color=_cluster_color(c), alpha=.35, linewidth=0)
        ax.plot(index, smooth[:, j], color=_cluster_color(c), lw=2.6, label=f'{_cluster_name(c)} (n={int(np.sum(lab == c))})')
        for i, x in enumerate(index):
            rows.append(dict(K=k, scope='all mice', subject='all', session_index=x, cluster_label=c,
                             n_sessions=int(totals[i]), n_in_cluster=int(counts[i, j]), fraction=raw[i, j],
                             n_sessions_window=int(n_window[i]), fraction_window=smooth[i, j]))
    ax.set_xlim(.5, index[-1] + .5)
    ax.set_ylim(-.02, 1.02)
    ax.set_ylabel('Fraction of sessions', fontsize=12)
    ax.set_title('All mice pooled (every session counted once)', loc='left', fontsize=14, weight='bold', color=INK)
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False, fontsize=11, title='Strategy', title_fontsize=11)
    _style(ax)
    ax.tick_params(labelbottom=False)
    strip = fig.add_axes([.06, .585, .80, .06], sharex=ax)
    present = np.vstack([np.isin(index, t.session_number[t.subject.eq(m)]) for m in mice]).astype(float)
    strip.bar(index, totals, width=.85, color='#9aa5b1')
    strip.set_ylabel('Sessions\nper index', fontsize=10)
    strip.set_xlabel('Held-out session index within mouse (chronological)', fontsize=12)
    strip.set_ylim(0, len(mice) + .5)
    strip.set_yticks(range(0, len(mice) + 1, 2))
    _style(strip)
    last = {m: int(present[i].nonzero()[0].max()) + 1 for i, m in enumerate(mice)}
    fig.text(.06, .538, 'Grey bars: number of sessions at each index.  Last session index per mouse: '
             + ', '.join(f'{m} {v}' for m, v in last.items()), fontsize=10.5, color=NOTE, va='top')

    # One panel per mouse.
    ncol = 3
    nrow = int(np.ceil(len(mice) / ncol))
    w, h, gap_x, gap_y, top = .25, .15 if nrow <= 2 else .1, .045, .09, .475
    for i, mouse in enumerate(mice):
        r, col = divmod(i, ncol)
        x0, y0 = .06 + col * (w + gap_x), top - (r + 1) * h - r * gap_y
        ax = fig.add_axes([x0, y0, w, h])
        g = t[t.subject.eq(mouse)]
        own = np.arange(1, int(g.session_number.max()) + 1)
        counts, totals = _counts(g, lab, codes, own)
        smooth, n_window = _window_fraction(counts, totals)
        for j, c in enumerate(codes):
            ax.plot(own, smooth[:, j], color=_cluster_color(c), lw=2)
            for q, x in enumerate(own):
                rows.append(dict(K=k, scope='mouse', subject=mouse, session_index=x, cluster_label=c,
                                 n_sessions=int(totals[q]), n_in_cluster=int(counts[q, j]), fraction=counts[q, j] / totals[q],
                                 n_sessions_window=int(n_window[q]), fraction_window=smooth[q, j]))
        session_labels = lab[g.row.to_numpy()]
        ax.scatter(g.session_number, np.full(len(g), 1.09), marker='s', s=36 if len(g) < 40 else 16,
                   c=[_cluster_color(c) for c in session_labels], linewidth=0, clip_on=False)
        ax.set_xlim(.5, own[-1] + .5)
        ax.set_ylim(-.02, 1.02)
        ax.set_title(f'{mouse} ({len(g)} sessions)', loc='left', fontsize=13, weight='bold', color=INK, pad=24)
        if col == 0:
            ax.set_ylabel('Fraction of sessions', fontsize=11)
        ax.set_xlabel('Session index (chronological)', fontsize=10.5)
        _style(ax)
    fig.text(.04, .006, f'Squares above each mouse panel: the cluster of every session. Lines: fraction of sessions in each cluster '
                       f'within a centred {2*HALF+1}-session window (fewer sessions at the edges).\n'
                       'Pooled panel: raw fraction at each index (dots) and the same window over indices (lines); later indices '
                       'contain fewer mice (grey bars), so they mostly reflect the mice with the most sessions.\n'
                       'Lines and squares use the cluster numbering and colours of the other pages of this report. Nothing is refitted or reclustered.',
             fontsize=11, color=NOTE, va='bottom')
    return fig, {'strategy_distribution_by_session_index': pd.DataFrame(rows)}
