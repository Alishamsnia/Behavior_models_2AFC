"""Version3 supplementary figures for each selection variant, six mice (run on a finished output folder).

    python -B -m post_analysis.m5_dynamic_selected_6mice.extras [--jobs 8]

Per variant, as version3 (post_analysis.m5_dynamic_selected.variant.run), with the same modules unchanged:
  04_groups/sequence_performance/      sequences.run
  07_hypothesis_followup/              followup.run
  10_block_age_and_sequences/          block_age.run + block_age_single_page.make
  exploration/                         exploration_hazard, exploration_alpha, exploration_strategy
  09_strategy_angle/, 01_input_tables/, selected_session_clusters.csv (inputs of the modules above)
then the 11-page report is re-rendered (page 10 uses the new sequence_performance tables, as in version3) and
finalize.variant adds the D / A0 / I key band to every new PDF. Top level: 00_selection/selection_overview.pdf
and 00_tier_trend/ (trend.run). Not produced: exploration/K3_star_signed_gains_by_m5_cluster.pdf, which needs the
four-feature star clustering run (fitted for MC06, MC07, MC08, YH24LG only).

The reused m5_raw_kmeans modules list the four original mice in module globals; six_mice() swaps in the six-mouse
lists only while they run (no source file is changed).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import multiprocessing
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from pypdf import PdfReader

from post_analysis.cluster_report_pages import pages, runs
from post_analysis.m5_dynamic_selected import naming
from post_analysis.m5_dynamic_selected import selection as v3
from post_analysis.m5_unit_l2_kmeans_five_features_6mice.data import COUNTS, IDS
from . import report, selection

BLOCK_BOOTSTRAP, SCAN_BOOTSTRAP = 1000, 2000          # version3 defaults
NEW_MOUSE_COLORS = {'MC16': '#c9b458', 'MC17': '#5f8fb4'}


@contextmanager
def six_mice():
    from post_analysis.m5_raw_kmeans import data as rd, plots as rp, sequences, exploration_hazard as eh
    saved = (rd.COUNTS, rd.SUBJECTS, rp.MOUSE_MARKERS, sequences.SUBJECTS, eh.MOUSE_COLORS)
    rd.COUNTS = dict(COUNTS)
    rd.SUBJECTS = tuple(COUNTS)
    rp.MOUSE_MARKERS = {m: pages.ALL_MOUSE_MARKERS[m] for m in COUNTS}
    sequences.SUBJECTS = tuple(COUNTS)
    eh.MOUSE_COLORS = {**eh.MOUSE_COLORS, **NEW_MOUSE_COLORS}
    try:
        yield
    finally:
        rd.COUNTS, rd.SUBJECTS, rp.MOUSE_MARKERS, sequences.SUBJECTS, eh.MOUSE_COLORS = saved


def variant_extras(out, vid, source=report.SOURCE):
    from threadpoolctl import threadpool_limits
    from post_analysis.zero_anchored_ward import behavior
    from post_analysis.m5_raw_kmeans import (core as raw_core, sequences, followup, block_age, block_age_single_page,
                                             exploration_hazard, exploration_alpha, exploration_strategy)
    from post_analysis.m5_dynamic_selected import finalize, relabel
    from post_analysis.m5_dynamic_selected.variant import strategy_table
    root = out/naming.FOLDERS[vid]
    for folder in ('04_groups/sequence_performance', '07_hypothesis_followup', '10_block_age_and_sequences',
                   '10_all_clusters_block_age_and_sequences_K3', 'exploration', '09_strategy_angle', '01_clustering_input',
                   '01_input_tables'):
        if (root/folder).exists():
            raise FileExistsError(f'{root/folder} exists; remove the supplementary folders first')
    (root/'01_clustering_input').mkdir()
    (root/'09_strategy_angle').mkdir()
    for name in ('window_metrics_parameters', 'signed_feature_values', 'positive_feature_values'):
        shutil.copy2(source/'01_clustering_input'/f'{name}.csv', root/'01_clustering_input'/f'{name}.csv')
    raw = pd.read_csv(root/'01_clustering_input/window_metrics_parameters.csv')
    signed = pd.read_csv(root/'01_clustering_input/signed_feature_values.csv')
    table = pd.read_csv(out/'00_selection/session_selection_table.csv')
    runs._same_rows(raw, signed, table)
    labels = raw[IDS].assign(variant=vid, K=3, cluster_label=table[f'group_{vid}'].astype(int))
    if set(labels.cluster_label) != {1, 2, 3}:
        raise ValueError(f'{vid}: every group must be non-empty')
    labels.to_csv(root/'selected_session_clusters.csv', index=False)
    geom = raw_core.normalize(signed[list(raw_core.FEATURES)].to_numpy())      # the four M5 mechanisms, as version3
    strategy_table(raw, geom, labels).to_csv(root/'09_strategy_angle/strategy_angle_by_session.csv', index=False)
    path = source/'06_audit/reaction_time_trials.csv'
    trials = runs._trials(path)
    block_trials = pd.read_csv(path, float_precision='round_trip')
    ll = labels.reset_index(drop=True)
    exploration_hazard.FOCUS = 1
    with threadpool_limits(limits=1), relabel.groups(vid), six_mice():
        tagged = behavior.attach(trials, ll)
        sequences.run(tagged, ll, root/'04_groups/sequence_performance')
        followup.run(tagged, ll, root/'07_hypothesis_followup')
        block_age.run(block_trials, ll, root, BLOCK_BOOTSTRAP, SCAN_BOOTSTRAP, 3)
        block_age_single_page.make(root/'10_all_clusters_block_age_and_sequences_K3', 3)
        exploration_hazard.run(root, K=3)
        exploration_alpha.run(root, K=3)
        relabel.DIGIT_CELLS = True
        try:
            exploration_strategy.run(root, K=3)
        finally:
            relabel.DIGIT_CELLS = False
    (root/'10_all_clusters_block_age_and_sequences_K3').rename(root/'10_block_age_and_sequences')
    # Re-render the 11-page report so page 10 uses the published sequence_performance tables (as version3).
    from .pipeline import render_variant
    render_variant(out, vid)
    counts = {g: int(labels.cluster_label.eq(g).sum()) for g in (1, 2, 3)}
    finalize.variant(root, vid, counts)
    return vid


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, default=report.DEFAULT_OUT)
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    out = args.out
    if not (out/'completion.json').exists():
        raise SystemExit(f'{out} is not a finished selection run')
    with ProcessPoolExecutor(max_workers=max(1, min(args.jobs, len(v3.VARIANT_IDS))),
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        for vid in pool.map(variant_extras, [out]*len(v3.VARIANT_IDS), v3.VARIANT_IDS):
            print(f'Supplementary figures: {vid}', flush=True)

    from post_analysis.m5_dynamic_selected import finalize, relabel, trend
    table = pd.read_csv(out/'00_selection/session_selection_table.csv')
    observed = pd.read_csv(report.SOURCE/'05_cluster_tables/observed_session_metrics.csv')
    with relabel.groups(None), six_mice():
        selection.figures(table, out/'00_selection')
        trend.run(out, table, observed)
    finalize.shared(out)
    print('Selection overview and tier trend written', flush=True)

    pdfs = {str(p.relative_to(out)): len(PdfReader(p).pages) for p in sorted(out.rglob('*.pdf'))}
    bad = [k for k, v in pdfs.items() if k.endswith('04_groups/K3_report.pdf') and v != 11]
    if bad or sum(k.endswith('04_groups/K3_report.pdf') for k in pdfs) != len(v3.VARIANT_IDS):
        raise RuntimeError(f'K3 reports must have 11 pages: {bad}')
    readme = out/'README.md'
    note = ('\n## Supplementary figures (as version3)\n\nEach variant folder also holds `04_groups/sequence_performance/`, '
            '`07_hypothesis_followup/`, `10_block_age_and_sequences/`, `exploration/` (hazard, history alpha, strategy '
            'sequences and trajectory), `09_strategy_angle/` and `01_input_tables/`; the top level holds '
            '`00_selection/selection_overview.pdf` and `00_tier_trend/`. Not produced: the star-gain comparison '
            '(`exploration/K3_star_signed_gains_by_m5_cluster.pdf`), because the four-feature star run exists only for '
            'MC06, MC07, MC08 and YH24LG.\n')
    if 'Supplementary figures' not in readme.read_text():
        readme.write_text(readme.read_text() + note)
    files = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(out.rglob('*')) if p.is_file() and p.name != 'completion.json'}
    (out/'completion.json').write_text(json.dumps(dict(pdf_pages=pdfs, sha256=files), indent=2) + '\n')
    print(f'Done: {out} ({len(pdfs)} PDFs)')


if __name__ == '__main__':
    main()
