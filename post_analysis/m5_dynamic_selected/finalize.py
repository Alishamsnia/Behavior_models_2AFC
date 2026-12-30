"""Make the published folder read as D / A0 / I throughout.

1. Every PDF page and PNG gets a group key band on top (colour, name, meaning, session count).
2. Files and folders inherited from the clustering renderers are renamed (no cluster / kmeans / K3 / C1 names).
3. CSV group-id columns become `group` with values D / A0 / I; README / JSON text is rewritten likewise.
"""
import io
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image
from pypdf import PageObject, PdfReader, PdfWriter, Transformation

from post_analysis.m5_raw_kmeans import plots
from . import relabel, selection, naming

COLORS = {g: plots.COLORS[g - 1] for g in selection.GROUPS}
MEANING = {1: 'selected: unique dynamic-context contribution',
           2: 'dynamic component active, not selected',
           3: 'dynamic component inactive (weight <= 0.001)'}
ID_VALUES = {**{str(g): n for g, n in selection.GROUPS.items()}, **{f'{g}.0': n for g, n in selection.GROUPS.items()},
             **{f'C{g}': n for g, n in selection.GROUPS.items()}}
ID_COLUMNS = {'cluster_label': 'group', 'cluster': 'group', 'cluster_K3': 'group', 'cluster_a': 'group_a',
              'cluster_b': 'group_b'}
OTHER_COLUMNS = {'n_cluster_sessions': 'n_group_sessions', 'cluster_window_id': 'm5_window_id'}
TEXT_HINT = re.compile(r'[Cc]luster|K-means|kmeans|\bC[123]\b|K3|K ?= ?3')


def path_rules(vid):
    n = naming.GROUP_FOLDERS
    return [
        (re.compile(r'kmeans_cluster_([123])_'), lambda m: f'group_{n[int(m.group(1))]}_'),
        (re.compile(r'kmeans_sequence_by_cluster'), 'sequence_by_group'),
        (re.compile(r'kmeans_sequence_'), 'sequence_'),
        (re.compile(r'(?<![A-Za-z])cluster_([123])(?![0-9])'), lambda m: f'group_{n[int(m.group(1))]}'),
        (re.compile(r'(?<![A-Za-z0-9])C([123])_'), lambda m: f'{n[int(m.group(1))]}_'),
        (re.compile(r'04_clusters_K3'), '04_groups'),
        (re.compile(r'10_all_clusters_block_age_and_sequences_K3'), '10_block_age_and_sequences'),
        (re.compile(r'05_cluster_tables'), '05_group_tables'),
        (re.compile(r'01_clustering_input'), '01_input_tables'),
        (re.compile(r'selected_session_clusters'), 'session_groups'),
        (re.compile(r'session_clusters_used'), 'session_groups_used'),
        (re.compile(r'clustering_profiles_equal_mouse'), 'group_profiles_equal_mouse'),
        (re.compile(r'cross_cluster'), 'cross_group'),
        (re.compile(r'all_clusters'), 'all_groups'),
        (re.compile(r'by_m5_cluster|by_cluster'), 'by_group'),
        (re.compile(r'(?<![A-Za-z0-9])K3_'), 'selection_'),
    ]


def rename_path(text, vid):
    # Keep existing file names (including K3_report.pdf); rename directory components only.
    from pathlib import PurePosixPath
    parts = str(text).split('/')
    return '/'.join(part if PurePosixPath(part).suffix else relabel.rewrite(part, path_rules(vid)) for part in parts)


# ---------------------------------------------------------------- key band
def _band(width_pt, vid, counts, dpi=72):
    """A key band `width_pt` wide: one row of D / A0 / I entries, or one entry per row on narrow pages."""
    fs = float(np.clip(width_pt / 95, 9, 15))
    head = (f'{naming.TITLES[vid]} | Selected and Active, unselected both have dynamic weight > 0.001'
            if vid else 'Dynamic-context groups | Selected means the selection rule is satisfied')
    entries = [naming.GROUP_DEFINITIONS[g] + (f' (n = {counts[g]} sessions)' if counts else '')
               for g in selection.GROUPS]
    pad, sq, line = .015 * width_pt, fs * .85, fs * 1.75

    def draw(stacked, size):
        rows = 1 + (3 if stacked else 1)
        height = line * rows + fs * .9
        fig = plt.figure(figsize=(width_pt / 72, height / 72), dpi=dpi)
        fig.patch.set_facecolor('white')
        r = fig.canvas.get_renderer()
        y = lambda row: 1 - (fs * .45 + line * (row + .5)) / height
        t = fig.text(pad / width_pt, y(0), head, fontsize=size * .92, color='.2', va='center')
        right = t.get_window_extent(r).x1 * 72 / dpi
        x = pad
        for i, (g, label) in enumerate(zip(selection.GROUPS, entries)):
            row = 1 + (i if stacked else 0)
            if stacked:
                x = pad
            fig.add_artist(Rectangle((x / width_pt, y(row) - sq / 2 / height), sq / width_pt, sq / height,
                                     transform=fig.transFigure, color=COLORS[g]))
            txt = fig.text((x + sq * 1.5) / width_pt, y(row), label, fontsize=size, va='center', weight='bold')
            end = txt.get_window_extent(r).x1 * 72 / dpi
            right = max(right, end)
            x = end + 2.2 * size
        fig.add_artist(plt.Line2D([0, 1], [.5 / height, .5 / height], transform=fig.transFigure, color='.7', lw=.8))
        return fig, height, right

    for stacked in (False, True):
        size = fs
        while True:
            fig, height, right = draw(stacked, size)
            if right <= width_pt - pad or (not stacked and size < fs * .95) or size < 6:
                break
            plt.close(fig); size *= .93
        if right <= width_pt - pad or stacked:
            return fig, height
        plt.close(fig)


def _band_pdf(width_pt, vid, counts):
    with matplotlib.rc_context({'pdf.fonttype': 42}):
        fig, height = _band(width_pt, vid, counts)
        buf = io.BytesIO(); fig.savefig(buf, format='pdf'); plt.close(fig)
    return PdfReader(buf).pages[0], height


def add_key_pdf(path, vid, counts, cache):
    reader = PdfReader(path)
    if reader.pages and 'Selected: active dynamic component' in (reader.pages[0].extract_text() or ''):
        return len(reader.pages)
    writer = PdfWriter()
    for page in reader.pages:
        box = page.mediabox
        x0, y0, w, h = float(box.left), float(box.bottom), float(box.width), float(box.height)
        key = round(w, 1)
        if key not in cache:
            cache[key] = _band_pdf(w, vid, counts)
        band, bh = cache[key]
        new = PageObject.create_blank_page(width=w, height=h + bh)
        new.merge_transformed_page(page, Transformation().translate(-x0, -y0))
        new.merge_transformed_page(band, Transformation().translate(0, h))
        writer.add_page(new)
    tmp = path.with_suffix('.pdf.tmp')
    with tmp.open('wb') as f:
        writer.write(f)
    tmp.replace(path)
    return len(reader.pages)


def add_key_png(path, vid, counts):
    im = Image.open(path).convert('RGB')
    dpi = im.info.get('dpi', (150, 150))[0] or 150
    width_pt = im.width * 72 / dpi
    fig, height = _band(width_pt, vid, counts, dpi=dpi)
    buf = io.BytesIO(); fig.savefig(buf, format='png', dpi=dpi, facecolor='white'); plt.close(fig)
    band = Image.open(buf).convert('RGB').resize((im.width, max(1, round(height * dpi / 72))))
    out = Image.new('RGB', (im.width, im.height + band.height), 'white')
    out.paste(band, (0, 0)); out.paste(im, (0, band.height))
    out.save(path, dpi=(dpi, dpi))


# ---------------------------------------------------------------- tables and text
def relabel_csv(path, vid, compiled, keep=()):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    for old, new in ID_COLUMNS.items():
        if old not in frame:
            continue
        values = frame[old].map(lambda v: ID_VALUES.get(v, v))
        if new in frame and old != new:
            if not frame[new].map(lambda v: ID_VALUES.get(v, v)).equals(values):
                raise ValueError(f'{path}: {old} and {new} disagree')
            frame = frame.drop(columns=old)
        else:
            frame[old] = values
            frame = frame.rename(columns={old: new})
    if 'group' in frame:
        frame['group'] = frame['group'].map(lambda v: ID_VALUES.get(v, v))
    if vid and 'K' in frame and set(frame['K']) <= {'3'}:
        frame = frame.drop(columns='K')
    frame = frame.rename(columns=OTHER_COLUMNS)
    for c in frame.columns:
        if re.match(r'group_(A[1-4]|R[1-3]|T)$', c):
            frame[c] = frame[c].map(lambda v: ID_VALUES.get(v, v))
    for c in frame.columns:
        if c in keep:
            continue
        col = frame[c]
        if col.str.contains(TEXT_HINT, regex=True).any():
            frame[c] = col.map(lambda v: relabel.rewrite(rename_path(v, vid or 'K3'), compiled) if TEXT_HINT.search(v) else v)
    frame.to_csv(path, index=False)


def relabel_text(path, vid, compiled):
    text = path.read_text()
    new = relabel.rewrite(rename_path(text, vid or 'K3'), compiled)
    new = re.sub(r'\bK-means\b', 'selection', new)
    if new != text:
        path.write_text(new)


def rename_tree(root, vid):
    for p in sorted(root.rglob('*'), key=lambda p: len(p.parts), reverse=True):
        new = rename_path(p.name, vid)
        if new != p.name:
            target = p.with_name(new)
            if target.exists():
                raise FileExistsError(target)
            p.rename(target)


def variant(root, vid, counts):
    compiled = relabel.rules(vid)
    rename_tree(root, vid)
    cache, pages = {}, 0
    for pdf in sorted(root.rglob('*.pdf')):
        pages += add_key_pdf(pdf, vid, counts, cache)
    for png in sorted(root.rglob('*.png')):
        add_key_png(png, vid, counts)
    # Keep numerical table schemas and stable integer group codes.
    for f in sorted(list(root.rglob('*.md')) + list(root.rglob('*.json'))):
        relabel_text(f, vid, compiled)
    return pages


def shared(stage):
    """00_selection and 00_tier_trend: tables use D / A0 / I; figures get the generic key."""
    cache = {}
    for folder in ('00_selection', '00_tier_trend'):
        for pdf in sorted((stage / folder).glob('*.pdf')):
            add_key_pdf(pdf, None, None, cache)


def leftover_names(stage):
    bad = re.compile(r'[Cc]luster|kmeans|K3|(?<![A-Za-z0-9])C[123]_')
    return [str(p.relative_to(stage)) for p in stage.rglob('*') if bad.search(p.name)]
