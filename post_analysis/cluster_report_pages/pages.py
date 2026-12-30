"""Shared pages 3 and 4 (same structure for every run; the run supplies values and wording).

Page 3: the 2 x 2 per-session scatter of the run's primary quantity (unchanged design), plus
a row of three cluster profiles (raw NLL, signed gain or the run's equivalent, normalized
clustering input): all clusters superimposed, mean +/- SEM across sessions as a shaded band,
points connected across Sensory / Action history / WSLS history / Dynamic context.

Page 4: cluster strip | the run's two heatmaps | mouse strip, onto which heatmap.add_loss_panels
inserts the three model-loss panels.
"""
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

from .behavior_pages import COLORS

MOUSE_MARKERS = {'MC06': 'o', 'MC07': 's', 'MC08': '^', 'YH24LG': 'D'}
MOUSE_COLORS = ['#52677e', '#bf8f66', '#819c91', '#9a82ac']
# Markers / strip colours for runs with more mice (the first four are the ones above, unchanged).
ALL_MOUSE_MARKERS = {**MOUSE_MARKERS, 'MC16': 'v', 'MC17': 'P'}
ALL_MOUSE_COLORS = MOUSE_COLORS + ['#c9b458', '#5f8fb4']
FEATURE_NAMES = ['Sensory', 'Action history', 'WSLS history', 'Dynamic context']
FEATURE_TICKS = ['Sensory', 'Action\nhistory', 'WSLS\nhistory', 'Dynamic\ncontext']
INK, NOTE = '#1f303c', '#52616b'
SEPARATOR = '#111111'   # cluster boundaries: dark, contrasts with RdBu, white-red and viridis cells
SEPARATOR_EDGE = [pe.Stroke(linewidth=4.2, foreground='white'), pe.Normal()]   # thin white rim for dark cells


def cluster_profile(ax, values, lab, k, title, ylabel, zero=None, ticks=FEATURE_TICKS):
    """Mean +/- SEM (across sessions) per cluster, all clusters superimposed."""
    n = len(ticks)
    x = np.arange(n)
    for c in range(1, k+1):
        v = values[lab == c]
        if len(v) == 0:
            continue
        mean = v.mean(axis=0)
        sem = v.std(axis=0, ddof=1)/np.sqrt(len(v)) if len(v) > 1 else np.zeros(n)
        ax.fill_between(x, mean-sem, mean+sem, color=COLORS[c-1], alpha=.22, lw=0)
        ax.plot(x, mean, '-o', color=COLORS[c-1], lw=2.2, ms=6, label=f'C{c} (n={len(v)})')
    if zero is not None:
        ax.axhline(zero[0], color='#8a969e', ls=':', lw=1)
        if zero[1]:
            ax.text(n-.85, zero[0], zero[1], fontsize=10, color='#8a969e', va='bottom', ha='right')
    ax.set_xticks(x, ticks, fontsize=12)
    ax.set_xlim(-.3, n-.7)
    ax.set_title(title, loc='left', fontsize=15, pad=12, weight='bold')
    ax.set_ylabel(ylabel, fontsize=12)
    ax.tick_params(labelsize=11)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_box_aspect(1)
    ax.legend(frameon=False, fontsize=10, loc='best')


def gains_page(spec, subject, lab, k):
    """spec: scatter=(matrix, ylabel, reference_line), title, subtitle, caption, profiles=[3 x (title, ylabel, matrix, zero)].
    Optional: names / ticks (feature names, default the four mechanisms), markers (mouse -> marker, default four mice).
    Four features: 2 x 2 scatter grid (the original layout); more: 2 x 3, columns aligned with the profile row."""
    values, ylabel, reference = spec['scatter']
    names = spec.get('names', FEATURE_NAMES)
    ticks = spec.get('ticks', FEATURE_TICKS)
    markers = spec.get('markers', MOUSE_MARKERS)
    fig = plt.figure(figsize=(21, 24))
    rng = np.random.default_rng(11)
    for j in range(len(names)):
        box = ([.07+(j % 2)*.47, .66-(j//2)*.27, .38, .2] if len(names) == 4
               else [.07+(j % 3)*.315, .66-(j//3)*.27, .25, .2])
        ax = fig.add_axes(box)
        for c in range(1, k+1):
            for mouse, marker in markers.items():
                ix = np.flatnonzero((lab == c) & (subject == mouse))
                ax.scatter(c+rng.uniform(-.15, .15, len(ix)), values[ix, j], marker=marker,
                           color=COLORS[c-1], s=38, edgecolors='white', linewidths=.4)
            if np.any(lab == c):
                ax.plot([c-.23, c+.23], [np.median(values[lab == c, j])]*2, color='#263238', lw=2.5)
        ax.axhline(reference, color='#8a969e', ls=':', lw=1)
        ax.set_xticks(range(1, k+1), [f'C{c}' for c in range(1, k+1)])
        ax.set_xlim(.5, k+.5)
        ax.set_title(names[j], loc='left', fontsize=17, pad=12, weight='bold')
        ax.set_ylabel(ylabel, fontsize=13)
        ax.tick_params(labelsize=12)
        ax.spines[['top', 'right']].set_visible(False)
    handles = [plt.Line2D([], [], marker=m, ls='', color='#52616b', label=s, ms=8) for s, m in markers.items()]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.96, .935), ncol=len(markers), frameon=False, fontsize=12)
    fig.text(.07, .965, spec['title'].format(k=k), fontsize=25, weight='bold', color=INK)
    fig.text(.07, .94, spec['subtitle'], fontsize=13, color=NOTE)
    fig.text(.07, .335, 'Cluster profiles: mean +/- SEM across sessions (shaded), all clusters superimposed',
             fontsize=18, weight='bold', color=INK)
    for i, (title, ylab, matrix, zero) in enumerate(spec['profiles']):
        ax = fig.add_axes([.07+i*.315, .08, .25, .22])
        cluster_profile(ax, np.asarray(matrix, float), lab, k, title, ylab, zero, ticks=ticks)
    fig.text(.07, .015, spec['caption'], fontsize=11, color=NOTE)
    return fig


def heatmap_order_default(theta, eligible, lab):
    """Cluster number, then sensory-to-action angle theta, then input order (the M5 / standalone rule)."""
    theta = np.nan_to_num(theta, nan=np.pi)
    return np.array(sorted(np.flatnonzero(eligible), key=lambda i: (lab[i], theta[i], i)), int)


def heatmap_page(spec, subject, order, lab_all, k):
    """spec: panels=[2 x dict(title, matrix, cmap, vmin, vmax, cbar, ticks, ticklabels)], title, subtitle, caption.
    Optional: ticks (feature tick labels, default the four mechanisms), markers (mouse order, default four mice)."""
    lab = lab_all[order]
    feature_ticks = spec.get('ticks', FEATURE_TICKS)
    mouse_names = list(spec.get('markers', MOUSE_MARKERS))
    mouse_colors = ALL_MOUSE_COLORS[:len(mouse_names)]
    mice = np.array([mouse_names.index(s) for s in subject[order]])
    # Optional extra panels (e.g. fitted weights) after the two standard panels; each carries its own column
    # labels ('ticks'). With exactly two panels the layout is unchanged.
    extra = spec['panels'][2:]
    ratios = [4*len(p['ticks_columns'])/len(feature_ticks) for p in extra]
    fig = plt.figure(figsize=(17*(8.49+sum(ratios)+.18*len(extra))/8.49, 15), facecolor='white')
    gs = fig.add_gridspec(1, 4+len(extra), left=.14, right=.95, bottom=.20, top=.80,
                          width_ratios=[.19, 4, 4, *ratios, .30], wspace=.18)
    axes = [fig.add_subplot(gs[0, i]) for i in range(4+len(extra))]
    mouse_ax = axes.pop()
    axes.insert(3, mouse_ax)            # axes order: strip, panel 1, panel 2, mouse strip, extra panels
    data_axes = axes[1:3] + axes[4:]
    n = len(order)
    axes[0].imshow((lab-1)[:, None], aspect='auto', interpolation='nearest', cmap=ListedColormap(COLORS[:k]), vmin=0, vmax=k-1)
    images = []
    for ax, panel in zip(data_axes, spec['panels']):
        images.append(ax.imshow(np.asarray(panel['matrix'], float)[order], aspect='auto', interpolation='nearest',
                                cmap=panel['cmap'], vmin=panel['vmin'], vmax=panel['vmax']))
        columns = panel.get('ticks_columns', feature_ticks)
        ax.set_xticks(range(len(columns)), columns, fontsize=13)
        ax.tick_params(axis='x', length=0, pad=12)
        ax.set_title(panel['title'], loc='left', fontsize=18, weight='bold', pad=20, color=INK)
    axes[3].imshow(mice[:, None], aspect='auto', interpolation='nearest', cmap=ListedColormap(mouse_colors), vmin=0,
                   vmax=len(mouse_names)-1)
    for ax in axes:
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_ylim(n-.5, -.5)
    for ax in (axes[0], axes[3]):
        ax.set_xticks([])
    axes[3].set_title('Mouse', fontsize=12, pad=20)
    for c in range(1, k+1):
        ix = np.flatnonzero(lab == c)
        if len(ix):
            axes[0].text(-1.1, (ix[0]+ix[-1])/2, f'C{c}\nn = {len(ix)}', ha='right', va='center', fontsize=14,
                         color=COLORS[c-1], weight='bold', clip_on=False)
    for y in np.flatnonzero(lab[1:] != lab[:-1])+.5:
        for ax in axes:
            ax.axhline(y, color=SEPARATOR, lw=2.4, path_effects=SEPARATOR_EDGE)
    for ax, image, panel in zip(data_axes, images, spec['panels']):
        box = ax.get_position()
        cax = fig.add_axes([box.x0, .105, box.width, .015])
        cb = fig.colorbar(image, cax=cax, orientation='horizontal', ticks=panel['ticks'])
        cb.ax.set_xticklabels(panel['ticklabels'])
        for label, side in zip(cb.ax.get_xticklabels(), ('left', 'center', 'right')):
            label.set_ha(side)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=11, length=0, pad=5)
        cb.set_label(panel['cbar'], fontsize=12, labelpad=7)
    fig.text(.14, .945, spec['title'].format(k=k), fontsize=28, weight='bold', color=INK)
    fig.text(.14, .905, spec['subtitle'].format(n=n), fontsize=15, color=NOTE)
    fig.legend(handles=[Patch(facecolor=c, label=m) for c, m in zip(mouse_colors, mouse_names)],
               loc='upper right', bbox_to_anchor=(.95, .88), frameon=False, ncol=len(mouse_names), fontsize=12)
    fig.text(.14, .045, spec['caption'].replace('White lines', 'Black lines'), fontsize=11, color=NOTE)
    return fig, axes


def symmetric(matrix, label):
    m = np.asarray(matrix, float)
    limit = max(float(np.max(np.abs(m))), 1e-12)
    return dict(matrix=m, cmap='RdBu_r', vmin=-limit, vmax=limit, cbar=label,
                ticks=[-limit, 0, limit], ticklabels=[f'{-limit:.4f}', '0', f'{limit:.4f}'])


def sequential(matrix, label, cmap='viridis', lo=None, hi=None):
    m = np.asarray(matrix, float)
    lo = float(m.min()) if lo is None else lo
    hi = float(m.max()) if hi is None else hi
    return dict(matrix=m, cmap=cmap, vmin=lo, vmax=hi, cbar=label,
                ticks=[lo, (lo+hi)/2, hi], ticklabels=[f'{lo:.3g}', f'{(lo+hi)/2:.3g}', f'{hi:.3g}'])


M5_FULL = 'M5_joint_dynamic_wslsHist_action_hist'
WEIGHT_COLUMNS = ('weight_wsls', 'weight_action', 'weight_dynamic')
WEIGHT_TICKS = ['WSLS\nhistory', 'Action\nhistory', 'Dynamic\ncontext']
WEIGHT_CAPTION = ('Fitted weights: mixture weights of the WSLS, action-history and dynamic-context components in the full joint '
                  'M5 model fitted on each session\'s window (they sum to 1).')


def m5_weights(raw, model=M5_FULL):
    """(n_sessions, 3) fitted history weights of the full M5 model, columns WSLS, action, dynamic."""
    w = raw[[f'param__{model}__{c}' for c in WEIGHT_COLUMNS]].to_numpy(float)
    if not np.isfinite(w).all() or (w < -1e-12).any() or not np.allclose(w.sum(axis=1), 1, atol=1e-9):
        raise ValueError('M5 history weights must be finite, non-negative and sum to 1 in every session')
    return w


def m5_weights_panel(weights):
    return dict(title='Fitted M5 weights, w', ticks_columns=WEIGHT_TICKS,
                **sequential(weights, 'Fitted weight in the full M5 model (unitless; row sums to 1)', cmap='cividis', lo=0., hi=1.))
