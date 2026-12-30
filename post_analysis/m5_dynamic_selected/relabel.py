"""Rewrite cluster wording on every saved figure to the D / A0 / I selection groups.

The reused renderers label groups 1..3 as clusters C1..C3. Inside `groups(vid)`
every Figure.savefig first rewrites text artists, table cells, and tick-label
formatters, so the figures need no change to the reused modules.
"""
from contextlib import contextmanager
import re

from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.ticker import FixedFormatter, FuncFormatter
from matplotlib.category import StrCategoryFormatter

from . import naming

NAMES = {str(k): v for k, v in naming.GROUP_NAMES.items()}
# Set True only while rendering figures whose bare '1'/'2'/'3' text cells are group labels (strategy sequences).
DIGIT_CELLS = False


def rules(vid):
    vid = vid or 'Dynamic-context selection'
    legend = 'D = selected, A0 = active dynamic not selected, I = inactive dynamic'
    source = 'groups were selected on the plotted held-out test sessions; comparisons are descriptive'
    return [
        # Clustering-specific prose that does not apply to a selection rule.
        (re.compile(r'[Cc]lusters describe absolute positive predictive gains \(strategy and magnitude together\)\. '
                    r'They are not estimates of strategy-use probabilities\.'),
         f'Groups come from the {vid} selection rule (dynamic-context gain), not from clustering these gains.'),
        (re.compile(r'K-means uses positive gains without any normalization\.'),
         f'Groups come from the {vid} selection rule, not from these gains.'),
        (re.compile(r'Exploratory partitions; cluster numbers are local to K\.'),
         f'Groups: D = selected, A0 = active dynamic not selected, I = inactive dynamic ({vid}).'),
        (re.compile(r' ?Cluster numbers refer to the new M5 partition\.'), ''),
        (re.compile(r'The cluster labels refer to the M5 partition\.'), f'Groups: D / A0 / I ({vid} selection).'),
        (re.compile(r'(\d+) assigned M5 held-out sessions'), r'\1 M5 held-out sessions'),
        (re.compile(r'\(same choices produced the labels\)'), f'({source})'),
        (re.compile(r'K ?= ?3: cluster fingerprints'), f'{vid}: profiles of groups D / A0 / I'),
        (re.compile(r'\(C1 = highest mean (positive )?sensory gain\)'), f'({legend})'),
        (re.compile(r'C1 = highest mean (positive )?sensory gain'), legend),
        (re.compile(r'[Cc]lusters? (are )?numbered by descending mean (positive )?sensory gain\.?'), f'Groups: {legend}.'),
        (re.compile(r'Cluster \(pooled median theta\):[^\n]*'), 'Group (pooled median theta)'),
        (re.compile(r'Block-duration awareness and sequence dynamics across the 3 [^\n]*'),
         f'Block-duration awareness and sequence dynamics: {vid} groups D / A0 / I'),
        (re.compile(r'Five pooled clusters'), 'Three selection groups'),
        (re.compile(r'K = 5 \| average cluster'), f'{vid} | average group'),
        (re.compile(r'the unnormalized clustering input'), 'the unnormalized positive gains'),
        (re.compile(r'(Existing )?[Uu]nnormalized K-means K ?= ?3 labels'), f'{vid} selection groups'),
        (re.compile(r'[Uu]nnormalized K-means K ?= ?3'), f'{vid} selection'),
        (re.compile(r'K-means K ?= ?3'), f'{vid} selection'),
        (re.compile(r'K-means clustering, no normalization'), f'dynamic-context selection {vid}'),
        (re.compile(r'[Uu]nnormalized K-means|raw-gain K-means|M5 unnormalized K-means'), 'dynamic-context selection'),
        (re.compile(r'New K-means labels'), 'Selection groups'),
        (re.compile(r'K-means'), 'selection'),
        (re.compile(r'\bCluster ([123])\b'), lambda m: NAMES[m.group(1)]),
        (re.compile(r'\bcluster ([123])\b'), lambda m: NAMES[m.group(1)]),
        (re.compile(r'\bC([123])\b'), lambda m: NAMES[m.group(1)]),
        (re.compile(r'\bK ?= ?3\b'), vid),
        (re.compile(r'\bK3\b'), vid),
        (re.compile(r'\bclusters\b'), 'groups'), (re.compile(r'\bClusters\b'), 'Groups'),
        (re.compile(r'\bcluster\b'), 'group'), (re.compile(r'\bCluster\b'), 'Group'),
        (re.compile(r'\bA0\b'), 'Active, unselected'),
        (re.compile(r'\bD\b'), 'Selected'),
        (re.compile(r'\bI\b'), 'Inactive'),
        (re.compile(r'\b(A[1-4]|R[1-3]|T)\b'), lambda m: naming.TITLES[m.group(1)]),
        (re.compile(r'3 groups'), 'three dynamic-context selection groups'),
        (re.compile(r'\bE:'), 'Common sequence:'),
        (re.compile(r'\bF:'), 'Rare sequence:'),
        (re.compile(r'/ E\b'), '/ Common sequence'),
        (re.compile(r'/ F\b'), '/ Rare sequence'),
    ]


def rewrite(text, compiled):
    for pattern, repl in compiled:
        text = pattern.sub(repl, text)
    return text


def apply(fig, compiled):
    for artist in fig.findobj(Text):
        old = artist.get_text()
        if old:
            new = rewrite(old, compiled)
            if new != old:
                artist.set_text(new)
    renderer = fig.canvas.get_renderer()
    width = fig.bbox.width
    for artist in fig.texts:
        if artist.get_text() and artist.get_ha() == 'left':
            box = artist.get_window_extent(renderer)
            available = width * .985 - box.x0
            if box.width > available > 0:
                artist.set_fontsize(max(6., artist.get_fontsize() * available / box.width))
    for legend in fig.legends + [ax.get_legend() for ax in fig.axes if ax.get_legend()]:
        box = legend.get_window_extent(renderer)
        if box.width > width * .9:
            factor = width * .9 / box.width
            for text in legend.get_texts(): text.set_fontsize(max(6., text.get_fontsize()*factor))
    for ax in fig.axes:
        if DIGIT_CELLS:
            ticks = set(ax.get_xticklabels()) | set(ax.get_yticklabels())
            for artist in ax.texts:
                if artist not in ticks and artist.get_text() in NAMES:
                    artist.set_text('')  # group colour is explained by the full legend
        for table in ax.tables:
            for cell in table.get_celld().values():
                t = cell.get_text(); new = rewrite(t.get_text(), compiled)
                if new != t.get_text():
                    t.set_text(new)
        for axis in (ax.xaxis, ax.yaxis):
            fmt = axis.get_major_formatter()
            # Fixed tick labels (FuncFormatter in matplotlib >= 3.x set_ticks(labels=...)), categorical ticks.
            if isinstance(fmt, (FixedFormatter, StrCategoryFormatter, FuncFormatter)) and not getattr(fmt, '_groups_wrapped', False):
                wrapped = FuncFormatter(lambda x, pos, old=fmt: rewrite(old(x, pos), compiled).replace('Active, unselected', 'Active,\nunselected'))
                wrapped._groups_wrapped = True
                axis.set_major_formatter(wrapped)


@contextmanager
def groups(vid):
    compiled = rules(vid)
    original = Figure.savefig

    def savefig(fig, *args, **kwargs):
        if not getattr(fig, '_groups_relabelled', False):
            apply(fig, compiled)
            fig._groups_relabelled = True
        return original(fig, *args, **kwargs)

    Figure.savefig = savefig
    try:
        yield
    finally:
        Figure.savefig = original
