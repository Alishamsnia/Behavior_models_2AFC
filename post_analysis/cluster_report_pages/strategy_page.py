"""Page 9 (strategy): cluster sequences, binned and sliding cluster rates, and the run's clustering
values session by session (raw, smoothed, pooled), all on the 128 held-out test sessions.

Chronology: within each mouse, held-out test sessions sorted by sliding-window id (= session date).
Relative progress p = (session rank) / (n_mouse - 1), so the first session is 0 and the last is 1.

One window rule for the whole page: width 20% of progress, step 10% (half overlap), 9 windows
starting at 0, 10, ..., 80%. A session belongs to window [a, a + 20%) (the last window also holds
p = 1). With 30-36 sessions per mouse this is 6-7 sessions per window.

Pooled values give every mouse equal weight: compute per mouse, then average the four mice
(SEM across mice). Nothing is refitted or reclustered.
"""
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .behavior_pages import COLORS, NUMBER
from .pages import FEATURE_NAMES, INK, NOTE

WIDTH, STEP = .20, .10
STARTS = np.round(np.arange(0, 1 - WIDTH + 1e-9, STEP), 10)
BINS = 5                                   # the existing pooled trajectory: five 20% progress bins
UNRESOLVED = '#BDBDBD'
FEATURE_COLORS = ['#1b1b1b', '#8c510a', '#35978f', '#e08214', '#7b3294', '#c51b7d', '#4d9221']   # 5th: internal bias; 6th/7th: short/long lapse (seven-feature run)
FEATURE_MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X']
GRID = '#e6eaed'
PAGE_W = 30.
LEFT, RIGHT = 3.6, .8                      # inches; left margin holds the row labels


def chronology(raw):
    """Session table in chronological order within mouse, with rank, progress and window membership."""
    t = raw.reset_index().rename(columns={'index': 'row'})
    t = t.sort_values(['subject', 'window_id'], kind='stable').reset_index(drop=True)
    if not t.groupby('subject').window_id.apply(lambda s: s.is_monotonic_increasing and s.is_unique).all():
        raise ValueError('held-out sessions are not uniquely ordered by window id')
    g = t.groupby('subject')
    t['rank'] = g.cumcount()
    t['n_mouse'] = g.session_id.transform('size')
    t['session_number'] = t['rank'] + 1
    t['progress'] = t['rank'] / (t.n_mouse - 1)
    t['progress_bin'] = np.minimum((t.progress * BINS + 1e-9).astype(int), BINS - 1)
    return t


def members(progress, start):
    last = start >= STARTS[-1] - 1e-9
    upper = progress <= 1 + 1e-9 if last else progress < start + WIDTH - 1e-9
    return (progress >= start - 1e-9) & upper


def _cluster_name(c):
    return 'Unresolved' if c == 0 else f'C{c}'


def _cluster_color(c):
    return UNRESOLVED if c == 0 else COLORS[c - 1]


def cluster_rates(t, lab, k):
    """Per-mouse sliding-window cluster fractions and the equal-mouse pooled mean."""
    codes = sorted(set(range(1, k + 1)) | set(np.unique(lab[t.row])))
    rows = []
    for mouse, g in t.groupby('subject', sort=False):
        for w, a in enumerate(STARTS):
            m = g[members(g.progress.to_numpy(), a)]
            labs = lab[m.row]
            for c in codes:
                rows.append(dict(subject=mouse, window=w + 1, start_percent=100 * a, end_percent=100 * (a + WIDTH),
                                 center_session=m.session_number.mean(), first_session=m.session_number.min(),
                                 last_session=m.session_number.max(), n_sessions=len(m), cluster_label=c,
                                 fraction=float(np.mean(labs == c))))
    per_mouse = pd.DataFrame(rows)
    pooled = (per_mouse.groupby(['window', 'start_percent', 'end_percent', 'cluster_label']).fraction
              .agg(['mean', 'count']).reset_index().rename(columns={'mean': 'fraction', 'count': 'n_mice'}))
    pooled['center_percent'] = pooled.start_percent + 100 * WIDTH / 2
    return per_mouse, pooled, codes


def binned_rates(t, lab, codes):
    rows = []
    for (mouse, b), g in t.groupby(['subject', 'progress_bin']):
        for c in codes:
            rows.append(dict(subject=mouse, progress_bin=b, n_sessions=len(g), cluster_label=c,
                             fraction=float(np.mean(lab[g.row] == c))))
    per_mouse = pd.DataFrame(rows)
    pooled = per_mouse.groupby(['progress_bin', 'cluster_label']).fraction.mean().reset_index()
    counts = t.groupby('progress_bin').size()
    return per_mouse, pooled, counts


def smoothed(t, values):
    """Per mouse: window mean +/- SEM across the window's sessions; pooled: mean +/- SEM across mice."""
    rows = []
    for mouse, g in t.groupby('subject', sort=False):
        for w, a in enumerate(STARTS):
            m = g[members(g.progress.to_numpy(), a)]
            v = values[m.row]
            rows.append(dict(subject=mouse, window=w + 1, start_percent=100 * a, center_session=m.session_number.mean(),
                             center_percent=100 * (a + WIDTH / 2), n_sessions=len(m),
                             mean=v.mean(axis=0), sem=v.std(axis=0, ddof=1) / np.sqrt(len(v))))
    per_mouse = pd.DataFrame(rows)
    pooled = []
    for w, g in per_mouse.groupby('window'):
        means = np.vstack(g['mean'])
        pooled.append(dict(window=w, center_percent=g.center_percent.iloc[0], n_mice=len(g),
                           mean=means.mean(axis=0), sem=means.std(axis=0, ddof=1) / np.sqrt(len(g))))
    return per_mouse, pd.DataFrame(pooled)


class Sheet:
    """Inch-based placement on one tall page (y measured from the top)."""

    def __init__(self, height):
        self.h = height
        self.fig = plt.figure(figsize=(PAGE_W, height), facecolor='white')

    def axes(self, x, top, w, h):
        return self.fig.add_axes([x / PAGE_W, 1 - (top + h) / self.h, w / PAGE_W, h / self.h])

    def text(self, x, top, s, **kw):
        kw.setdefault('va', 'top')
        return self.fig.text(x / PAGE_W, 1 - top / self.h, s, **kw)


def _style(ax, grid=False):
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=11)
    ax.grid(False)


def _section(sheet, top, number, title, note):
    sheet.text(.6, top, f'{number}  {title}', fontsize=22, weight='bold', color=INK)
    sheet.text(.6, top + .55, note, fontsize=13, color=NOTE)
    sheet.fig.add_artist(plt.Line2D([.6 / PAGE_W, 1 - RIGHT / PAGE_W], [1 - (top - .25) / sheet.h] * 2,
                                    color='#c9d1d6', lw=1.2, transform=sheet.fig.transFigure))


def _cluster_legend(sheet, x, top, codes):
    for i, c in enumerate(codes):
        ax = sheet.axes(x + i * 1.6, top, .38, .3)
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, color=_cluster_color(c)))
        ax.axis('off')
        sheet.text(x + i * 1.6 + .48, top + .02, _cluster_name(c), fontsize=13, color=INK)


def _sequences(sheet, top, t, lab, codes):
    mice = list(dict.fromkeys(t.subject))
    n_max = t.n_mouse.max()
    width = PAGE_W - LEFT - RIGHT - 1.2
    cell = width / n_max
    row_h = .62
    ax = sheet.axes(LEFT, top, cell * n_max, row_h * len(mice))
    for r, mouse in enumerate(mice):
        g = t[t.subject.eq(mouse)]
        for _, s in g.iterrows():
            c = lab[s.row]
            ax.add_patch(plt.Rectangle((s['rank'], r), 1, 1, facecolor=_cluster_color(c), edgecolor='white', lw=1.5))
            ax.text(s['rank'] + .5, r + .5, f'C{c}' if c else 'U', ha='center', va='center', fontsize=10, weight='bold',
                    color='#222222' if c in (5,) or c == 0 else 'white')
        ax.text(len(g) + .3, r + .5, f'n = {len(g)}', va='center', fontsize=12, color=NOTE)
        ax.text(-.4, r + .5, mouse, va='center', ha='right', fontsize=15, color=INK)
    ax.set_xlim(0, n_max)
    ax.set_ylim(len(mice), 0)
    ax.set_yticks([])
    ticks = [1, *range(5, n_max + 1, 5)]
    ax.set_xticks(np.array(ticks) - .5, [str(v) for v in ticks])
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(labelsize=12)
    ax.set_xlabel('Held-out session number (chronological within each mouse)', fontsize=13)
    return row_h * len(mice)


def _stack(ax, x, fractions, codes):
    ax.stackplot(x, *[fractions[c] for c in codes], colors=[_cluster_color(c) for c in codes],
                 edgecolor='white', linewidth=.8)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, .25, .5, .75, 1], ['0%', '25%', '50%', '75%', '100%'])
    _style(ax, grid=False)


def _binned_panel(ax, pooled, counts, codes):
    bottom = np.zeros(BINS)
    for c in codes:
        v = pooled[pooled.cluster_label.eq(c)].set_index('progress_bin').fraction.reindex(range(BINS), fill_value=0).to_numpy()
        ax.bar(range(BINS), v, bottom=bottom, color=_cluster_color(c), edgecolor='white', lw=1.2, width=.78)
        for b in range(BINS):
            if v[b] >= .06:
                ax.text(b, bottom[b] + v[b] / 2, f'{100 * v[b]:.0f}%', ha='center', va='center', fontsize=11,
                        weight='bold', color='#222222' if c in (5, 0) else 'white')
        bottom += v
    for b in range(BINS):
        ax.text(b, 1.03, f'{counts.get(b, 0)} sessions', ha='center', va='bottom', fontsize=11, color=NOTE)
    ax.set_xticks(range(BINS), [f'{20 * b}-{20 * b + 20}%' for b in range(BINS)])
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, .25, .5, .75, 1], ['0%', '25%', '50%', '75%', '100%'])
    ax.set_xlabel('Progress through each mouse\'s held-out sessions', fontsize=13)
    ax.set_ylabel('Mean within-mouse fraction', fontsize=13)
    _style(ax, grid=False)


def _row_label(sheet, top, h, title, ylabel):
    sheet.text(.6, top + h / 2 - .35, textwrap.fill(title, 24), fontsize=13.5, weight='bold', color=INK, va='center')
    sheet.text(.6, top + h / 2 + .25, textwrap.fill(ylabel, 30), fontsize=10.5, color=NOTE, va='top')


def _reference(ax, zero):
    """Chance / zero line only when it falls inside the automatic y range (it never sets the range)."""
    if zero is not None:
        lo, hi = ax.get_ylim()
        if lo <= zero[0] <= hi:
            ax.axhline(zero[0], color='#8a969e', ls=':', lw=1)
        ax.set_ylim(lo, hi)


def _series_row(sheet, top, x, profile, lab=None, sem=None, xlabel=None, titles=False, names=FEATURE_NAMES):
    """One row: one panel per feature then all superimposed. lab colours points by cluster (raw rows).
    Four features keep the original panel width; more features shrink the panels to fit the page."""
    title, ylabel, matrix, zero = profile
    nf = len(names)
    gap, h = 1.05, 2.55
    panel_w = min(4.25, (PAGE_W - LEFT - RIGHT - nf * gap) / (nf + 1))
    for j in range(nf + 1):
        ax = sheet.axes(LEFT + j * (panel_w + gap), top, panel_w, h)
        cols = range(nf) if j == nf else [j]
        for f in cols:
            color = FEATURE_COLORS[f]
            if sem is not None:
                ax.fill_between(x, matrix[:, f] - sem[:, f], matrix[:, f] + sem[:, f], color=color, alpha=.18, lw=0)
            if lab is not None and j < nf:
                ax.plot(x, matrix[:, f], '-', color='#9aa5ad', lw=1.2, zorder=1)
                ax.scatter(x, matrix[:, f], c=[_cluster_color(c) for c in lab], s=58, edgecolors='white',
                           linewidths=.5, zorder=2)
            else:
                ax.plot(x, matrix[:, f], '-', marker=FEATURE_MARKERS[f], color=color, lw=1.8, ms=4.5,
                        label=names[f])
        _reference(ax, zero)
        ax.margins(x=.03)
        _style(ax)
        if titles:
            ax.set_title(f'All {NUMBER[nf]} superimposed' if j == nf else names[j], loc='left', fontsize=14,
                         weight='bold', color=INK, pad=10)
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=11)
    _row_label(sheet, top, h, title, ylabel)
    return h


def _feature_legend(sheet, x, top, names=FEATURE_NAMES):
    x = min(x, PAGE_W - RIGHT - 3.3 * len(names))
    for f in range(len(names)):
        ax = sheet.axes(x + f * 3.3, top, .55, .3)
        ax.plot([0, 1], [.5, .5], color=FEATURE_COLORS[f], lw=2)
        ax.plot([.5], [.5], marker=FEATURE_MARKERS[f], color=FEATURE_COLORS[f], ms=6)
        ax.axis('off')
        sheet.text(x + f * 3.3 + .65, top + .02, names[f], fontsize=13, color=INK)


ROW_PITCH = 3.55          # panel height + x labels + spacing
MOUSE_HEAD = .75


def page_height(n_mice):
    head = 2.4
    a = .9 + 3.4 + .9 + 5.6 + .9 + 4.6 + .6
    b = 1.6 + n_mice * (MOUSE_HEAD + 3 * ROW_PITCH) + .3
    d = 1.6 + MOUSE_HEAD + 3 * ROW_PITCH
    return head + a + 2 * b + d + 1.8


def strategy_page(run, k):
    """Return (figure, tables). run.page3['profiles'] supplies the three value rows (same as page 3)."""
    lab = np.asarray(run.labels[k], int)
    t = chronology(run.raw)
    mice = list(dict.fromkeys(t.subject))
    names = list(getattr(run, 'features', FEATURE_NAMES))
    profiles = [(title, ylabel, np.asarray(matrix, float), zero) for title, ylabel, matrix, zero in run.page3['profiles']]
    rates, pooled_rates, codes = cluster_rates(t, lab, k)
    bins_mouse, bins_pooled, counts = binned_rates(t, lab, codes)
    sizes = rates.drop_duplicates(['subject', 'window']).n_sessions
    window_text = (f'Sliding window: {WIDTH:.0%} of each mouse\'s held-out sessions, step {STEP:.0%} (half overlap), '
                   f'{len(STARTS)} windows; {sizes.min()}-{sizes.max()} sessions per window.')

    sheet = Sheet(page_height(len(mice)))
    sheet.text(.6, .6, f'{k} clusters: strategy over time', fontsize=30, weight='bold', color=INK)
    sheet.text(.6, 1.3, f'{run.method}  |  {len(t)} held-out test sessions  |  chronological order within each mouse  |  '
               + window_text, fontsize=14, color=NOTE)
    y = 2.4

    # A. Cluster (strategy) per session
    _section(sheet, y, 'A', 'Strategy of each held-out session', 'One cell per held-out session, labelled with its cluster. '
             'Cluster numbers and colours as on every other page of this report.')
    _cluster_legend(sheet, PAGE_W - RIGHT - 1.6 * len(codes), y + .05, codes)
    y += 1.4
    y += _sequences(sheet, y, t, lab, codes) + 1.4
    sheet.text(.6, y - .2, 'Pooled over mice (each mouse weighted equally)', fontsize=15, weight='bold', color=INK)
    y += .5
    ax = sheet.axes(LEFT, y, 10.5, 4.2)
    _binned_panel(ax, bins_pooled, counts, codes)
    ax.set_title('Binned: five 20% progress bins (no overlap)', loc='left', fontsize=14, weight='bold', color=INK, pad=24)
    ax = sheet.axes(LEFT + 13.2, y, 10.5, 4.2)
    x = np.sort(pooled_rates.center_percent.unique())
    frac = {c: pooled_rates[pooled_rates.cluster_label.eq(c)].sort_values('window').fraction.to_numpy() for c in codes}
    _stack(ax, x, frac, codes)
    ax.set_xlim(x[0], x[-1])
    ax.set_xticks(x, [f'{v:.0f}%' for v in x])
    ax.set_xlabel('Window centre (progress through each mouse\'s held-out sessions)', fontsize=13)
    ax.set_ylabel('Mean within-mouse fraction', fontsize=13)
    ax.set_title('Sliding: 20% window, 10% step', loc='left', fontsize=14, weight='bold', color=INK, pad=24)
    y += 5.6
    sheet.text(.6, y - .2, 'Sliding-window cluster rates per mouse', fontsize=15, weight='bold', color=INK)
    y += .5
    gap = 1.15
    panel_w = min(5.2, (PAGE_W - LEFT - RIGHT - (len(mice) - 1) * gap) / len(mice))
    for i, mouse in enumerate(mice):
        ax = sheet.axes(LEFT + i * (panel_w + gap), y, panel_w, 3.2)
        g = rates[rates.subject.eq(mouse)]
        xs = g.drop_duplicates('window').sort_values('window').center_session.to_numpy()
        frac = {c: g[g.cluster_label.eq(c)].sort_values('window').fraction.to_numpy() for c in codes}
        _stack(ax, xs, frac, codes)
        n = int(t[t.subject.eq(mouse)].n_mouse.iloc[0])
        ax.set_xlim(xs[0], xs[-1])
        ax.set_title(f'{mouse}  (n = {n})', loc='left', fontsize=14, weight='bold', color=INK, pad=10)
        ax.set_xlabel('Window centre (held-out session number)', fontsize=11)
        if i == 0:
            ax.set_ylabel('Fraction of sessions in window', fontsize=12)
    y += 4.6 + .6

    # B / C: per mouse, raw and smoothed
    smooth = [smoothed(t, p[2]) for p in profiles]
    for letter, title, note, is_smooth in (
            ('B', 'Clustering values, session by session', 'Each point is one held-out session in date order, coloured by its '
             f'cluster. Last column: the {NUMBER[len(names)]} values superimposed. Each panel has its own y range.', False),
            ('C', 'Clustering values, sliding-window average', 'Mean over the sessions in each window +/- SEM across those '
             'sessions (shaded). ' + window_text, True)):
        _section(sheet, y, letter, title, note)
        _feature_legend(sheet, PAGE_W - RIGHT - 13.2, y + .05, names)
        y += 1.6
        for m_i, mouse in enumerate(mice):
            g = t[t.subject.eq(mouse)]
            sheet.text(.6, y, mouse, fontsize=18, weight='bold', color=INK)
            y += MOUSE_HEAD
            for r, profile in enumerate(profiles):
                xlabel = None
                if r == 2:
                    xlabel = 'Window centre (held-out session number)' if is_smooth else 'Held-out session number'
                if is_smooth:
                    s = smooth[r][0]
                    s = s[s.subject.eq(mouse)].sort_values('window')
                    _series_row(sheet, y, s.center_session.to_numpy(), (*profile[:2], np.vstack(s['mean']), profile[3]),
                                sem=np.vstack(s['sem']), xlabel=xlabel, titles=(r == 0), names=names)
                else:
                    _series_row(sheet, y, g.session_number.to_numpy(), (*profile[:2], profile[2][g.row], profile[3]),
                                lab=lab[g.row], xlabel=xlabel, titles=(r == 0), names=names)
                y += ROW_PITCH
        y += .3

    # D: pooled chronological
    _section(sheet, y, 'D', 'Clustering values pooled over mice, chronological',
             f'Per mouse window means (as in C), then mean +/- SEM across the {NUMBER[len(mice)]} mice (shaded); each mouse weighted equally.')
    _feature_legend(sheet, PAGE_W - RIGHT - 13.2, y + .05, names)
    y += 1.6 + MOUSE_HEAD
    for r, profile in enumerate(profiles):
        p = smooth[r][1].sort_values('window')
        _series_row(sheet, y, p.center_percent.to_numpy(), (*profile[:2], np.vstack(p['mean']), profile[3]),
                    sem=np.vstack(p['sem']), xlabel='Window centre (% progress through each mouse\'s held-out sessions)' if r == 2 else None,
                    titles=(r == 0), names=names)
        y += ROW_PITCH
    sheet.text(.6, y + .2, f'Held-out sessions only (the {len(t)} test sessions of the sliding-window fits, the rows clustered on every '
               'page). Progress = session rank / (sessions of that mouse - 1). Rows: the three quantities of the page-3 cluster '
               'profiles.\nWindows are descriptive smoothing; neighbouring windows share half their sessions, so they are not '
               'independent. Nothing is refitted or reclustered.', fontsize=12, color=NOTE)

    tables = dict(
        page9_session_chronology=t.assign(cluster_label=lab[t.row])[['subject', 'window_id', 'session_id', 'session_number',
                                                                     'n_mouse', 'progress', 'progress_bin', 'cluster_label']],
        page9_sliding_cluster_rates_per_mouse=rates,
        page9_sliding_cluster_rates_pooled=pooled_rates,
        page9_binned_cluster_rates_per_mouse=bins_mouse,
        page9_binned_cluster_rates_pooled=bins_pooled,
    )
    smooth_rows = []
    for (title, *_), (per_mouse, pooled) in zip(profiles, smooth):
        for scope, frame in (('mouse', per_mouse), ('pooled', pooled)):
            for _, row in frame.iterrows():
                for f, name in enumerate(names):
                    smooth_rows.append(dict(quantity=title, scope=scope, subject=row.get('subject', 'all'), window=row['window'],
                                            center_percent=row['center_percent'], center_session=row.get('center_session', np.nan),
                                            n=row.get('n_sessions', row.get('n_mice')), feature=name,
                                            mean=row['mean'][f], sem=row['sem'][f]))
    tables['page9_sliding_values'] = pd.DataFrame(smooth_rows)
    return sheet.fig, tables
