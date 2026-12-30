"""Staged publication: sessions selected by the unique M5 dynamic-context contribution.

Run from the repository root:  OMP_NUM_THREADS=1 python -B -m post_analysis.m5_dynamic_selected
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
import pandas as pd
from pypdf import PdfReader

from post_analysis.zero_anchored_ward import behavior
from post_analysis.m5_raw_kmeans import core, data
from . import finalize, selection, trend, variant, naming

ROOT = data.BASE / 'pooled/clustering'
NAME = 'dynamic_context_selected_sessions_m5'
RAW_RUN = ROOT / 'sliding_window_pattern_exploration_zero_anchored_raw_kmeans_four_features_m5'
PROTECTED = [p for p in ROOT.iterdir() if p.name != NAME and not p.name.startswith(NAME)] if ROOT.exists() else []
# Raw-run folders whose K3 PDFs every variant must reproduce (same names, page counts, page sizes).
REFERENCE = {'04_clusters_K3': '04_groups', '10_all_clusters_block_age_and_sequences_K3': '10_block_age_and_sequences',
             '07_hypothesis_followup': '07_hypothesis_followup'}
LEFTOVER = re.compile(r'[Cc]luster|K-means|\bC[1-5]\b|\bK ?= ?[2-8]\b|\bK[2-8]\b')
_SHARED = {}


def tree_hashes(folders):
    return {str(p): data.sha(p) for folder in folders for p in sorted(folder.rglob('*')) if p.is_file()}


def _variant(args):
    vid, stage, shared, block_bootstrap, scan_bootstrap = args
    variant.run(vid, stage, shared, _SHARED['trials'], _SHARED['observed'], block_bootstrap, scan_bootstrap)
    from post_analysis.cluster_report_pages import runs, render
    runs.DYNAMIC = stage
    run = runs.dynamic_run(vid)
    tables, methods = render.render(run, 3, stage/vid/'04_groups')
    render.write_tables(tables, methods, 3, stage/vid/'05_group_tables')
    pd.DataFrame(dict(K=3, page=range(1, len(render.PAGE_TITLES)+1), analysis=render.PAGE_TITLES,
                      pdf='04_groups/K3_report.pdf')).to_csv(stage/vid/'05_group_tables/report_pages.csv', index=False)
    return vid


def _finalize(args):
    vid, stage, counts = args
    return vid, finalize.variant(stage / vid, vid, counts)


def text_audit(stage):
    hits = []
    for pdf in sorted(stage.rglob('*.pdf')):
        for i, page in enumerate(PdfReader(pdf).pages, 1):
            for line in (page.extract_text() or '').splitlines():
                if LEFTOVER.search(line):
                    hits.append(dict(pdf=str(pdf.relative_to(stage)), page=i, text=line.strip()[:200]))
    return pd.DataFrame(hits, columns=['pdf', 'page', 'text'])


def validate(stage):
    """Before finalize: every raw-run K3 figure has a counterpart with the same page count and page sizes."""
    rows = []
    dims = lambda r: [(round(float(p.mediabox.width), 2), round(float(p.mediabox.height), 2)) for p in r.pages]
    for vid in selection.VARIANT_IDS:
        for old, new in REFERENCE.items():
            for ref in sorted((RAW_RUN / old).rglob('*.pdf')):
                target = stage / vid / new / ref.relative_to(RAW_RUN / old)
                if not target.is_file():
                    raise RuntimeError(f'{vid}: missing counterpart of {ref.relative_to(RAW_RUN)}')
                a, b = dims(PdfReader(ref)), dims(PdfReader(target))
                if len(a) != len(b):
                    raise RuntimeError(f'{target}: {len(b)} pages, raw run has {len(a)}')
                # Selection titles and the group legend can change page dimensions.
                # Keep the same files and report page counts.
                rows.append(dict(variant=vid, reference=str(ref.relative_to(RAW_RUN)), figure=str(target.relative_to(stage)),
                                 pages=len(b), same_page_size=a == b))
        for name in ('hazard_hB_M2_vs_M5_by_cluster', 'history_alpha_by_cluster', 'star_signed_gains_by_m5_cluster',
                     'strategy_sequences_across_subjects', 'strategy_trajectory_pooled_equal_subjects'):
            if not (stage / vid / 'exploration' / f'K3_{name}.pdf').is_file():
                raise RuntimeError(f'{vid}: missing exploration figure {name}')
    return pd.DataFrame(rows)


def readme(stage, table):
    from .refresh_presentation import write_readme
    write_readme(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path, default=data.REPO / 'results_sliding_window')
    parser.add_argument('--raw-root', type=Path, default=data.RAW_ROOT)
    parser.add_argument('--block-bootstrap', type=int, default=1000)
    parser.add_argument('--scan-bootstrap', type=int, default=2000)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--variants', nargs='*', default=selection.VARIANT_IDS)
    parser.add_argument('--cached-inputs', action='store_true', help='Reuse audited session inputs and test trial exports; recompute group analyses')
    parser.add_argument('--replace', action='store_true',
                        help='Rebuild and replace an existing published folder (the old one is removed only after success)')
    args = parser.parse_args()
    if args.results_root.resolve() != (data.REPO / 'results_sliding_window').resolve():
        parser.error('The reused exploration renderers read the default results_sliding_window; other roots are not supported')
    out = ROOT / NAME
    previous = out.with_name(out.name + '.previous')
    if previous.exists():
        parser.error(f'Leftover from an earlier replacement: {previous}')
    if out.exists() and not args.replace:
        parser.error(f'Output already exists: {out} (use --replace to rebuild it)')
    lock = out.with_name(out.name + '.lock')
    try:
        lock.mkdir()
    except FileExistsError:
        parser.error(f'Another run may be active: {lock}')
    try:
        before = tree_hashes(PROTECTED)
        stage = Path(tempfile.mkdtemp(prefix=out.name + '.staging_', dir=ROOT))
        work = stage / '_work'; work.mkdir()
        print('STAGING', stage, flush=True)
        if args.cached_inputs:
            old_root = next(p for p in out.iterdir() if p.is_dir() and (p/'07_hypothesis_followup/tables/annotated_trials.csv').exists())
            inputs = old_root/('01_input_tables' if (old_root/'01_input_tables').exists() else '01_clustering_input')
            raw = pd.read_csv(inputs/'window_metrics_parameters.csv', float_precision='round_trip')
            signed = pd.read_csv(inputs/'signed_feature_values.csv', float_precision='round_trip')
            gains = signed[list(core.FEATURES)].to_numpy()
            trials = pd.read_csv(old_root/'07_hypothesis_followup/tables/annotated_trials.csv', float_precision='round_trip')
            trials = trials.drop(columns=['cluster_label', 'group'], errors='ignore')
            paired = pd.read_csv(RAW_RUN/'06_audit/paired_test_trial_losses.csv', float_precision='round_trip')
            sources = {str(p): data.sha(p) for p in (inputs/'window_metrics_parameters.csv', inputs/'signed_feature_values.csv', old_root/'07_hypothesis_followup/tables/annotated_trials.csv', RAW_RUN/'06_audit/paired_test_trial_losses.csv')}
        else:
            raw, gains, trials, _, _, paired, sources = data.collect(args.results_root)
            trials, _, raw_sources = data.raw_behavior(trials, args.raw_root); sources.update(raw_sources)
        published = pd.read_csv(RAW_RUN / '01_clustering_input/signed_feature_values.csv')
        pd.testing.assert_frame_equal(raw[data.IDS].reset_index(drop=True), published[data.IDS])
        np.testing.assert_allclose(gains, published[list(core.FEATURES)].to_numpy(), rtol=0, atol=1e-12)
        geom = core.normalize(gains)
        for name, values in (('signed_feature_values', gains), ('positive_feature_values', geom.positive)):
            pd.concat([raw[data.IDS], pd.DataFrame(values, columns=core.FEATURES)], axis=1).to_csv(work / f'{name}.csv', index=False)
        raw.to_csv(work / 'window_metrics_parameters.csv', index=False)
        trials.to_csv(work / 'reaction_time_trials.csv', index=False)
        observed = behavior.interpretation_metrics(trials)
        table = selection.run(raw, paired, stage / '00_selection', args.results_root, sources)
        table.to_csv(work / 'session_selection_table.csv', index=False)
        _SHARED.update(trials=trials, observed=observed)
        jobs = [(v, stage, work, args.block_bootstrap, args.scan_bootstrap) for v in args.variants]
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)), mp_context=multiprocessing.get_context('fork')) as pool:
            for vid in pool.map(_variant, jobs):
                print('finished', vid, flush=True)
        if list(args.variants) != selection.VARIANT_IDS:
            print('Partial variant list: staging kept, not published', flush=True)
            return
        from . import relabel
        with relabel.groups(None):
            trend.run(stage, table, observed)
        coverage = validate(stage)
        before_pages = {str(p.relative_to(stage)): len(PdfReader(p).pages) for p in stage.rglob('*.pdf')}
        n_png = len(list(stage.rglob('*.png')))
        jobs = [(v, stage, {g: int(table[f'group_{v}'].eq(g).sum()) for g in selection.GROUPS}) for v in selection.VARIANT_IDS]
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)), mp_context=multiprocessing.get_context('fork')) as pool:
            for vid, pages in pool.map(_finalize, jobs):
                print('labelled', vid, pages, 'pages', flush=True)
        finalize.shared(stage)
        # Original K3 report/file names are intentionally retained.
        after_pages = sorted(len(PdfReader(p).pages) for p in stage.rglob('*.pdf'))
        if after_pages != sorted(before_pages.values()) or len(list(stage.rglob('*.png'))) != n_png:
            raise RuntimeError('Page or image count changed while adding the group key')
        coverage['figure'] = [finalize.rename_path(f, f.split('/')[0]) for f in coverage.figure]
        missing = [f for f in coverage.figure if not (stage / f).is_file()]
        if missing:
            raise RuntimeError(f'Renamed figures not found: {missing[:5]}')
        coverage = coverage.rename(columns={'same_page_size': 'same_page_size_before_key'})
        coverage.to_csv(stage / '00_selection/figure_coverage.csv', index=False)
        hits = text_audit(stage)
        hits.to_csv(stage / '00_selection/group_text_audit.csv', index=False)
        print(f'Figures checked: {len(coverage)}; leftover cluster/K text lines: {len(hits)}', flush=True)
        changed = [p for p, h in sources.items() if data.sha(p) != h]
        if changed:
            raise RuntimeError(f'Inputs changed during the run: {changed[:5]}')
        if tree_hashes(PROTECTED) != before:
            raise RuntimeError('Existing clustering outputs changed during the run')
        shutil.rmtree(work)
        from .refresh_presentation import canonicalize, write_readme, write_logic_review
        write_readme(stage)
        canonicalize(stage)
        write_logic_review(stage)
        pdfs = {str(p.relative_to(stage)): len(PdfReader(p).pages) for p in sorted(stage.rglob('*.pdf'))}
        (stage / 'completion.json').write_text(json.dumps(dict(
            complete=True, variants=selection.VARIANT_IDS, n_sessions=len(table), pdf_pages=pdfs,
            sha256={str(p.relative_to(stage)): data.sha(p) for p in sorted(stage.rglob('*')) if p.is_file()}), indent=2) + '\n')
        if out.exists():
            out.rename(previous)
        stage.rename(out)
        if previous.exists():
            shutil.rmtree(previous)
        print('PUBLISHED', out, flush=True)
    except BaseException:
        if 'stage' in locals():
            print('Incomplete staging retained for diagnosis:', stage, flush=True)
        raise
    finally:
        lock.rmdir()
