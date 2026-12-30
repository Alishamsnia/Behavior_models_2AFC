"""Render the 8-page K-report of one run into a folder (nothing published is touched here).

Pages: 1 fingerprint, 2 methods (the run's own), 3 per-session scatter + cluster profiles,
4 session heatmaps with the model-loss panels, 5 choice behaviour, 6 RT by duration (square
panels), 7 RT mean/SEM, 8 transition-aligned RT, 9 strategy over time, 10 sequence dynamics. Nothing is refitted or reclustered.

    python -B -m post_analysis.cluster_report_pages.render RUN K OUT_DIR     (RUN: l2, linf, raw, standalone, star, dynamic_A1, ...)
"""
import json
import re
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pypdf import PdfReader, PdfWriter

from post_analysis.zero_anchored_ward import behavior
from . import behavior_pages, heatmap, pages, runs, sequence_page, strategy_page

PAGE_NAMES = ['1_fingerprint', '2_methods', '3_gains_raw_units', '4_session_heatmap', '5_choice_behavior',
              '6_reaction_time', '7_reaction_time_mean_sem', '8_reaction_time_transitions', '9_strategy',
              '10_sequence_dynamics']
NUMBER_WORD = {10: 'Ten', 11: 'Eleven', 12: 'Twelve'}
PAGE_TITLES = ['fingerprint', 'methods', 'gains_raw_units_and_cluster_profiles', 'session_heatmap_with_model_losses',
               *behavior_pages.TITLES_PAGE, 'strategy_over_time', 'sequence_dynamics_all_blocks']


def vectorize(fig):
    """Replace imshow tiles by vector meshes (editable in Illustrator) without moving cells."""
    for ax in fig.axes:
        limits = ax.get_xlim(), ax.get_ylim()
        for im in list(ax.images):
            values = im.get_array()
            left, right, bottom, top = im.get_extent()
            rows, cols = values.shape
            yy = np.linspace(top, bottom, rows+1) if im.origin == 'upper' else np.linspace(bottom, top, rows+1)
            ax.pcolormesh(np.linspace(left, right, cols+1), yy, values, cmap=im.get_cmap(), norm=im.norm,
                          shading='flat', linewidth=0, antialiased=False, rasterized=False, zorder=im.get_zorder())
            im.remove()
        for collection in ax.collections:
            collection.set_rasterized(False)
        ax.set_xlim(limits[0])
        ax.set_ylim(limits[1])
    return fig


def save(fig, target):
    for ax in fig.axes:            # no grid lines on any page
        ax.grid(False)
    vectorize(fig)
    fig.savefig(Path(target).with_suffix('.pdf'), facecolor='white')
    plt.close(fig)


def profile_table(run, k):
    lab = run.labels[k]
    rows = []
    for name, (title, ylabel, matrix, _) in zip(('raw', 'signed', 'normalized'), run.page3['profiles']):
        matrix = np.asarray(matrix, float)
        for c in range(1, k+1):
            v = matrix[lab == c]
            for j, feature in enumerate(run.features):
                rows.append(dict(K=k, panel=name, title=title, y=ylabel, cluster_label=c, feature=feature, n_sessions=len(v),
                                 mean=v[:, j].mean(), sem=v[:, j].std(ddof=1)/np.sqrt(len(v)) if len(v) > 1 else 0.))
    return pd.DataFrame(rows)


def render(run, k, dest):
    """Write K{k}_*.pdf pages, K{k}_report.pdf and companions into dest; return the report tables."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    ll = run.frame(k)
    lab = run.labels[k]
    subject = run.raw.subject.to_numpy()
    tagged = behavior.attach(run.trials, ll)
    trans, rare = behavior.event_tables(tagged)
    stats = behavior_pages.statistics_tables(tagged, trans, k)
    order = run.order(lab, k)
    if sorted(order) != sorted(np.flatnonzero(lab > 0)) or np.any(np.diff(lab[order]) < 0):
        raise RuntimeError(f'{run.key} K{k}: heatmap rows must cover every assigned session, grouped by cluster')
    records = {}

    def page4():
        fig, axes = pages.heatmap_page(run.page4, subject, order, lab, k)
        title, matrix, labels, note = run.run_panel
        panels = heatmap.figure25_panels(run.nll20, title, matrix, labels, registry=run.registry)
        return heatmap.add_loss_panels(fig, axes[0], axes[1], order, lab[order], panels, note=note,
                                       n_models=len(run.registry.all))

    def page5():
        fig, choice = behavior_pages.choice_page(tagged, trans, rare, k, run.method, cohort=run.cohort)
        records['choice'] = choice
        return fig

    def page7(error='sem'):
        fig = behavior_pages.mean_page(stats['condition_summary'], stats['pairwise_tests'], k, error=error)
        fig.set_size_inches(26, 26)
        return fig

    def page8():
        fig, aligned = behavior_pages.transition_page(trans, k)
        records['transition_summary'] = aligned
        return fig

    def page9():
        fig, strategy = strategy_page.strategy_page(run, k)
        records['strategy'] = strategy
        return fig

    def page10():
        published = Path(run.report_dirs(k)[0])/'sequence_performance'
        fig, seq = sequence_page.sequence_page(run, k, tagged, published if published.is_dir() else None)
        records['sequence'] = seq
        return fig

    def extra(maker):
        def make():
            fig, extra_tables = maker(run, k)
            records.setdefault('extra', {}).update(extra_tables)
            return fig
        return make

    makers = [lambda: run.page1(ll, k), lambda: run.page2(k), lambda: pages.gains_page(run.page3, subject, lab, k),
              page4, page5,
              lambda: behavior_pages.duration_page(stats['duration_binned_extended'], stats['binwise_pairwise_tests'], k),
              page7, page8, page9, page10, *[extra(maker) for _, maker in run.extra_pages]]
    names = PAGE_NAMES + [name for name, _ in run.extra_pages]
    plt.rcParams.update({'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42})
    writer, last = PdfWriter(), PdfWriter()
    with run.context():
        for i, (name, make) in enumerate(zip(names, makers, strict=True), 1):
            save(make(), dest/f'K{k}_{name}')
            if run.key == 'dynamic':
                from post_analysis.m5_dynamic_selected import finalize, naming
                vid = next(v for v in naming.FOLDERS if run.method == f'{v} selection')
                counts = {g: int((lab == g).sum()) for g in naming.GROUP_NAMES}
                finalize.add_key_pdf(dest/f'K{k}_{name}.pdf', vid, counts, {})
            page = PdfReader(dest/f'K{k}_{name}.pdf').pages[0]
            writer.add_page(page)
            if 5 <= i <= 8:
                last.add_page(page)
        save(page7('sd'), dest/f'K{k}_7_reaction_time_mean_sd')
        if run.key == 'dynamic':
            finalize.add_key_pdf(dest/f'K{k}_7_reaction_time_mean_sd.pdf', vid, counts, {})
    with (dest/f'K{k}_report.pdf').open('wb') as f:
        writer.write(f)
    with (dest/f'K{k}_updated_pages_5_to_8.pdf').open('wb') as f:
        last.write(f)
    (dest/f'K{k}_4_session_heatmap_illustrator.pdf').write_bytes((dest/f'K{k}_4_session_heatmap.pdf').read_bytes())
    (dest/'ILLUSTRATOR_README.md').write_text(
        f'# K{k} report figures\n\n{NUMBER_WORD[len(names)]} pages, the same structure in every clustering run and for every K. Individual PDFs embed '
        'TrueType fonts (editable text) and vector artwork, including vector heatmap cells. Open a PDF in Illustrator and use '
        'Save As to create an .ai file.\n\nPage 3: per-session scatter and cluster profiles (mean +/- SEM). Page 4: session '
        f'heatmaps with held-out NLL of the selected models, all {len(run.registry.all)} Figure-25 models and the gain-input models (Figure-25 '
        'names). Page 6: square panels. Page 9: strategy over time (20% sliding window, 10% step). Page 10: sequence dynamics (C-C-C, C-C-R-C, C-C-R), window centres 4-19.' + (' Page 11: strategy distribution across chronologically ordered sessions (fraction of sessions per cluster by session index).' if run.extra_pages else '') + ' Clusters are numbered by descending median sensory value, the dark bar on page 3 (C1 = most sensory).\n')
    if run.key == 'dynamic':
        from post_analysis.m5_dynamic_selected import relabel
        readme = dest/'ILLUSTRATOR_README.md'
        text = relabel.rewrite(readme.read_text(), relabel.rules(vid))
        text = re.sub(r'Groups are numbered by descending (?:mean|median) sensory value[^.\n]*\.', 'Groups follow the held-out test-session selection rule; no sensory ranking is used.', text)
        readme.write_text(text)
    tables = {f'K{k}_rt_{name}': frame for name, frame in stats.items()}
    tables[f'K{k}_rt_transition_summary'] = records['transition_summary']
    tables[f'K{k}_choice_behavior_plotted'] = records['choice']
    tables[f'K{k}_page3_cluster_profiles'] = profile_table(run, k)
    tables.update({f'K{k}_{name}': frame for name, frame in records['strategy'].items()})
    tables.update({f'K{k}_{name}': frame for name, frame in records['sequence'].items()})
    tables.update({f'K{k}_{name}': frame for name, frame in records.get('extra', {}).items()})
    tables[f'K{k}_page4_heatmap_row_order'] = run.raw.iloc[order].assign(cluster_label=lab[order], row=np.arange(len(order)))
    methods = behavior_pages.methods_record(k, run.method, stats['pairwise_tests'], stats['binwise_pairwise_tests'])
    return tables, methods


def write_tables(tables, methods, k, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(folder/f'{name}.csv', index=False)
    (folder/f'K{k}_rt_extension_methods.json').write_text(json.dumps(methods, indent=2)+'\n')


if __name__ == '__main__':
    key, k, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    run = dict(runs.all_runs())[key]()
    tables, methods = render(run, k, out)
    write_tables(tables, methods, k, out/'tables')
