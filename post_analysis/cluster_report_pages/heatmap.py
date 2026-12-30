"""Page 4: add held-out model-loss heatmaps to a run's own session heatmap page.

The run's page (cluster strip | its gain panels | mouse strip) is kept as drawn. Loss
panels are inserted between the cluster strip and the first gain panel, in this order:

  1. selected models (the truncated Figure-25 comparison),
  2. all 20 Figure-25 models,
  3. the models whose losses define this run's clustering input.

Every loss panel uses the same rows, the Figure-25 model names and one shared colour
scale (mean held-out NLL, nats/trial). Existing panels keep their size in inches; the
page grows to the right and at the bottom (for the rotated model names).
"""
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
import numpy as np

from . import model_nll
from .pages import SEPARATOR, SEPARATOR_EDGE

WARM = ListedColormap(plt.get_cmap('RdBu_r')(np.linspace(.5, 1, 256)))
COLUMN_IN = .42      # width of one model column (inches)
GAP_IN = .75         # gap between loss panels (inches)
LABEL_PT = 10.5
TITLE_COLOR = '#1f303c'
NOTE_COLOR = '#52616b'


def figure25_panels(nll20, run_title, run_matrix, run_labels, registry=model_nll.DEFAULT):
    """The three standard panels; nll20 is model_nll.aligned(raw, registry=registry) (columns = model ids)."""
    label = registry.label
    return [
        dict(title='Held-out NLL:\nselected models', matrix=nll20[list(registry.selected)].to_numpy(),
             labels=[label[m] for m in registry.selected]),
        dict(title=f'Held-out NLL:\nall {len(registry.all)} models (Figure 25)', matrix=nll20[list(registry.all)].to_numpy(),
             labels=[label[m] for m in registry.all]),
        dict(title=run_title, matrix=np.asarray(run_matrix, float), labels=list(run_labels)),
    ]


def _label_inches(labels, size=LABEL_PT):
    font = FontProperties(family='DejaVu Sans', size=size)
    return max(TextPath((0, 0), s, prop=font).get_extents().width for s in labels)/72


def _move(fig, old_w, old_h, shift, extra, threshold, keep):
    """Grow the page by `shift` inches on the left of the data panels and `extra` at the bottom."""
    new_w, new_h = old_w+shift, old_h+extra
    for ax in list(fig.axes):
        box = ax.get_position()
        x0 = box.x0*old_w + (0 if ax is keep else shift)
        y0 = box.y0*old_h + (extra if box.y0 >= threshold-1e-9 else 0)
        ax.set_position([x0/new_w, y0/new_h, box.width*old_w/new_w, box.height*old_h/new_h])
    for text in fig.texts:
        x, y = text.get_position()
        text.set_position((x*old_w/new_w, (y*old_h + (extra if y >= threshold else 0))/new_h))
    for legend in fig.legends:
        anchor = legend.get_bbox_to_anchor().transformed(fig.transFigure.inverted())
        y = anchor.y1*old_h + (extra if anchor.y1 >= threshold else 0)
        legend.set_bbox_to_anchor(((anchor.x1*old_w+shift)/new_w, y/new_h), transform=fig.transFigure)
    fig.set_size_inches(new_w, new_h)
    return new_w, new_h


def add_loss_panels(fig, strip, first, order, lab, panels, note=None, n_models=20):
    """strip: cluster-label axes; first: the first existing gain panel (new panels go before it)."""
    old_w, old_h = fig.get_size_inches()
    gain = first.get_position()
    gap_existing = GAP_IN
    widths = [len(p['labels'])*COLUMN_IN for p in panels]
    shift = sum(widths) + gap_existing*len(panels)
    # Room between the panel bottoms and the colorbars (which stay at .105-.12 of the old height).
    available = gain.y0*old_h - .12*old_h - .25
    extra = max(0., _label_inches([s for p in panels for s in p['labels']]) + .6 - available)
    x_in, y_in, h_in = gain.x0*old_w, gain.y0*old_h, gain.height*old_h
    new_w, new_h = _move(fig, old_w, old_h, shift, extra, gain.y0, strip)
    y_in += extra
    values = np.concatenate([p['matrix'].ravel() for p in panels])
    norm = Normalize(vmin=float(values.min()), vmax=float(values.max()))
    n = len(order)
    boundaries = np.flatnonzero(lab[1:] != lab[:-1])+.5
    image = None
    for panel, width in zip(panels, widths):
        ax = fig.add_axes([x_in/new_w, y_in/new_h, width/new_w, h_in/new_h])
        image = ax.imshow(panel['matrix'][order], aspect='auto', interpolation='nearest', cmap=WARM, norm=norm)
        ax.set_xticks(range(len(panel['labels'])), panel['labels'], rotation=90, fontsize=LABEL_PT)
        ax.tick_params(axis='x', length=0, pad=6)
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_ylim(n-.5, -.5)
        for y in boundaries:
            ax.axhline(y, color=SEPARATOR, lw=2.4, path_effects=SEPARATOR_EDGE)
        ax.set_title(panel['title'], loc='left', fontsize=15, weight='bold', pad=20, color=TITLE_COLOR)
        x_in += width+gap_existing
    left = gain.x0*old_w
    span = sum(widths)+gap_existing*(len(panels)-1)
    cax = fig.add_axes([left/new_w, .105*old_h/new_h, span/new_w, .015*old_h/new_h])
    ticks = [norm.vmin, np.log(2), norm.vmax] if norm.vmin < np.log(2) < norm.vmax else [norm.vmin, norm.vmax]
    cb = fig.colorbar(image, cax=cax, orientation='horizontal', ticks=ticks)
    cb.ax.set_xticklabels([f'{norm.vmin:.3f}', '0.693 (chance, ln 2)', f'{norm.vmax:.3f}'] if len(ticks) == 3
                          else [f'{t:.3f}' for t in ticks])
    for label, side in zip(cb.ax.get_xticklabels(), ['left', 'center', 'right'] if len(ticks) == 3 else ['left', 'right']):
        label.set_ha(side)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=11, length=0, pad=5)
    cb.set_label('Mean held-out NLL (nats/trial), one scale for all loss panels; higher = worse prediction', fontsize=12, labelpad=7)
    text = ('Loss panels: per-session mean negative log-likelihood on the held-out test trials, the values behind Figure 25 '
            f'(all {n_models} models are scored on the same trials in every session). Model names as in Figure 25.')
    if note:
        text += '\n' + note
    caption_x = min(t.get_position()[0] for t in fig.texts) if fig.texts else left/new_w
    fig.text(caption_x, .15/new_h, text, fontsize=11, color=NOTE_COLOR, va='bottom')
    return fig
