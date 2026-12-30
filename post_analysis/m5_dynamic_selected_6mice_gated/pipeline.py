"""Sensory-gated dynamic-context selection (tiers E1-E4), six M5 mice: 12-page K3 report per tier.

    python -B -m post_analysis.m5_dynamic_selected_6mice_gated [--jobs 4]

Inputs (read only): the five-feature six-mouse clustering run and the session table of
dynamic_context_selected_sessions_m5_6mice. Output: pooled/clustering/dynamic_context_selected_sessions_m5_6mice_sensory_gated/
(built in '.staging', renamed when complete; nothing is overwritten).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

from post_analysis.cluster_report_pages import runs
from post_analysis.m5_dynamic_selected import naming
from post_analysis.m5_unit_l2_kmeans_five_features_6mice.data import IDS
from . import report, selection

TABLE = runs.CLUSTERING/'dynamic_context_selected_sessions_m5_6mice'/'00_selection'/'session_selection_table.csv'
REPORT_PAGES = 12


def render_variant(out, vid):
    from post_analysis.cluster_report_pages import render
    run = report.build(vid, out=out)
    folder = out/naming.FOLDERS[vid]
    tables, methods = render.render(run, 3, folder/'04_groups')
    render.write_tables(tables, methods, 3, folder/'05_group_tables')
    return vid


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', type=Path, default=report.SOURCE)
    parser.add_argument('--table', type=Path, default=TABLE)
    parser.add_argument('--out', type=Path, default=report.DEFAULT_OUT)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--only', nargs='*', default=selection.VARIANT_IDS)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f'{args.out} exists; move or delete it first (nothing is overwritten).')
    staging = args.out.with_name(args.out.name + '.staging')
    if staging.exists():
        raise SystemExit(f'{staging} exists (an interrupted run?); delete it first.')

    sel = staging/'00_selection'
    sel.mkdir(parents=True)
    source = pd.read_csv(args.table)
    raw = pd.read_csv(args.source/'01_clustering_input/window_metrics_parameters.csv')
    runs._same_rows(raw, source)
    t = selection.assign_groups(source)
    t.to_csv(sel/'session_selection_table.csv', index=False)
    c = selection.counts(t)
    c.to_csv(sel/'group_counts_by_variant.csv', index=False)
    selection.overlap(t).to_csv(sel/'overlap_with_version3_rule_A4.csv', index=False)
    (sel/'selection_rules.json').write_text(selection.rules_json())
    trials = runs._trials(args.source/'06_audit/reaction_time_trials.csv')
    _, n_opto = report.mask_opto(trials)
    opto = trials.assign(opto=pd.to_numeric(trials.opto_tag, errors='coerce').fillna(0).gt(0)).groupby('subject').opto.agg(['sum', 'size'])
    opto.rename(columns={'sum': 'opto_trials', 'size': 'trials'}).to_csv(sel/'opto_trials_masked_by_mouse.csv')
    sources = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in
               [args.table, args.source/'01_clustering_input/window_metrics_parameters.csv',
                args.source/'06_audit/reaction_time_trials.csv']}
    (sel/'input_sources_sha256.json').write_text(json.dumps(sources, indent=2) + '\n')
    print(c.pivot(index='variant', columns='group', values='n_sessions')[['D', 'A0', 'I', selection.EXCLUDED]].to_string(), flush=True)
    print(f'Opto trials masked in behaviour pages: {n_opto}', flush=True)
    for vid in args.only:
        folder = staging/naming.FOLDERS[vid]
        folder.mkdir()
        t[IDS].assign(group=t[f'group_{vid}'].map(selection.GROUP_LABEL), cluster_label=t[f'group_{vid}'],
                      variant=vid, rule=selection.DESCRIPTION[vid]).to_csv(folder/'session_groups.csv', index=False)

    with ProcessPoolExecutor(max_workers=max(1, min(args.jobs, len(args.only))),
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        for vid in pool.map(render_variant, [staging]*len(args.only), args.only):
            print(f'Rendered {vid} report', flush=True)

    pdfs = {str(p.relative_to(staging)): len(PdfReader(p).pages) for p in sorted(staging.rglob('*.pdf'))}
    for vid in args.only:
        key = f'{naming.FOLDERS[vid]}/04_groups/K3_report.pdf'
        if pdfs.get(key) != REPORT_PAGES:
            raise RuntimeError(f'{key}: expected {REPORT_PAGES} pages, found {pdfs.get(key)}')
    lines = '\n'.join(f'| `{naming.FOLDERS[v]}/` | {v} | {selection.DESCRIPTION[v]} |' for v in args.only)
    (staging/'README.md').write_text(
        '# Sensory-gated dynamic-context selection, six mice\n\n'
        f'A stricter alternative to the version3 rules (`dynamic_context_selected_sessions_m5_6mice`, unchanged). Every session must '
        f'first pass a sensory gate: held-out test sensory gain >= {selection.GATE:g} nats/trial. Sessions failing it are '
        '"Not sensory-guided" (label 0) and excluded from every group comparison. Ratio rules are dropped (near-zero sensory '
        'gain inflated them, mostly MC16). Tiers require replication on the validation split, a block-bootstrap interval above '
        'zero, and (E4) the block-age M2 model beating the static HMM on the same test session.\n\n'
        '| Folder | Tier | Rule (with gate and dynamic weight > 0.001) |\n|---|---|---|\n' + lines + '\n\n'
        'Each `04_groups/K3_report.pdf` has 12 pages: the 11 pages of the version3-rule reports plus page 12, the sequence '
        'dynamics with every mouse weighted equally (mean and SEM across mice). Opto-stimulated trials are masked in all '
        'behaviour pages (`00_selection/opto_trials_masked_by_mouse.csv`); fits and gains still include them.\n\n'
        '`00_selection/`: session table (all gains, intervals, convergence, the version3-rule A4 group), counts per mouse, '
        'cross-table against A4, rules.\n')
    files = {str(p.relative_to(staging)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(staging.rglob('*')) if p.is_file()}
    (staging/'completion.json').write_text(json.dumps(dict(pdf_pages=pdfs, sha256=files), indent=2) + '\n')
    staging.rename(args.out)
    print(f'Done: {args.out}')
