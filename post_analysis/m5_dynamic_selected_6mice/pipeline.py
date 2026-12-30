"""Dynamic-context session selection (version3 rules A1-A4, R1-R3, T; groups D / A0 / I) for the six M5 mice.

    python -B -m post_analysis.m5_dynamic_selected_6mice [--jobs 8]

Inputs: the saved, audited inputs of the five-feature six-mouse clustering run (same 204 sessions, M5 gains,
fits, trials). Output: pooled/clustering/dynamic_context_selected_sessions_m5_6mice/ (built in '.staging',
renamed when complete; nothing is overwritten):
  00_selection/                 session table with every variant's group, counts, rules, version3 group check
  <variant folder>/04_groups/   the 11-page K3 report (D / A0 / I) and its per-page PDFs
  <variant folder>/05_group_tables/, session_groups.csv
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
from post_analysis.m5_dynamic_selected import selection as v3
from post_analysis.m5_unit_l2_kmeans_five_features_6mice.data import IDS, RESULTS
from . import report, selection

VERSION3 = runs.CLUSTERING/'version3'/'dynamic_context_selected_sessions_m5'
REPORT_PAGES = 11


def render_variant(out, vid):
    from post_analysis.cluster_report_pages import render
    run = report.build(vid, out=out)
    folder = out/naming.FOLDERS[vid]
    tables, methods = render.render(run, 3, folder/'04_groups')
    render.write_tables(tables, methods, 3, folder/'05_group_tables')
    return vid


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', type=Path, default=report.SOURCE, help='finished five-feature six-mouse run')
    parser.add_argument('--results-root', type=Path, default=RESULTS)
    parser.add_argument('--out', type=Path, default=report.DEFAULT_OUT)
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f'{args.out} exists; move or delete it first (nothing is overwritten).')
    staging = args.out.with_name(args.out.name + '.staging')
    if staging.exists():
        raise SystemExit(f'{staging} exists (an interrupted run?); delete it first.')
    if not (args.source/'completion.json').exists():
        raise SystemExit(f'{args.source} is not a finished five-feature run')

    sel = staging/'00_selection'
    sel.mkdir(parents=True)
    raw = pd.read_csv(args.source/'01_clustering_input/window_metrics_parameters.csv')
    signed = pd.read_csv(args.source/'01_clustering_input/signed_feature_values.csv')
    runs._same_rows(raw, signed)
    raw = raw.assign(**{c: signed[c] for c in ('sensory', 'dynamic_context_total')})
    paired = pd.read_csv(args.source/'06_audit/paired_test_trial_losses.csv')
    sources = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in
               [args.source/'01_clustering_input/window_metrics_parameters.csv',
                args.source/'01_clustering_input/signed_feature_values.csv', args.source/'06_audit/paired_test_trial_losses.csv']}
    t = selection.session_table(raw, paired, args.results_root, sources)
    check = selection.version3_check(t, VERSION3/'00_selection/session_selection_table.csv')
    print(f'Version3 check: identical groups for all {check.sessions.iloc[0]} version3 sessions in all {len(check)} variants', flush=True)
    t.to_csv(sel/'session_selection_table.csv', index=False)
    c = selection.counts(t)
    c.to_csv(sel/'group_counts_by_variant.csv', index=False)
    check.to_csv(sel/'version3_group_check.csv', index=False)
    (sel/'selection_rules.json').write_text(selection.rules_json())
    (sel/'input_sources_sha256.json').write_text(json.dumps(sources, indent=2) + '\n')
    print(c.pivot(index='variant', columns='group', values='n_sessions').reindex(v3.VARIANT_IDS)[['D', 'A0', 'I']].to_string(),
          flush=True)
    for vid in v3.VARIANT_IDS:
        folder = staging/naming.FOLDERS[vid]
        folder.mkdir()
        t[IDS].assign(group=t[f'group_{vid}'].map(naming.GROUP_NAMES), cluster_label=t[f'group_{vid}'],
                      variant=vid, rule=v3.DESCRIPTION[vid]).to_csv(folder/'session_groups.csv', index=False)

    with ProcessPoolExecutor(max_workers=max(1, min(args.jobs, len(v3.VARIANT_IDS))),
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        for vid in pool.map(render_variant, [staging]*len(v3.VARIANT_IDS), v3.VARIANT_IDS):
            print(f'Rendered {vid} report', flush=True)

    pdfs = {str(p.relative_to(staging)): len(PdfReader(p).pages) for p in sorted(staging.rglob('*.pdf'))}
    for vid in v3.VARIANT_IDS:
        key = f'{naming.FOLDERS[vid]}/04_groups/K3_report.pdf'
        if pdfs.get(key) != REPORT_PAGES:
            raise RuntimeError(f'{key}: expected {REPORT_PAGES} pages, found {pdfs.get(key)}')
    rule_lines = '\n'.join(f'| `{naming.FOLDERS[v]}/` | {v3.DESCRIPTION[v]} |' for v in v3.VARIANT_IDS)
    (staging/'README.md').write_text(
        '# Dynamic-context session selection, six mice\n\n'
        'Version3 rules (dynamic_context_selected_sessions_m5), unchanged, applied to the 204 held-out sessions of the six M5 mice '
        '(MC06, MC07, MC08, YH24LG, MC16, MC17). Every rule requires a fitted dynamic weight > 0.001.\n\n'
        '| Folder | Selection rule |\n|---|---|\n' + rule_lines + '\n\n'
        '**Selected (D)**: active dynamic component and rule satisfied. **Active, unselected (A0)**: dynamic weight > 0.001, rule not '
        'satisfied. **Inactive (I)**: dynamic weight <= 0.001. These are selection groups, not clusters.\n\n'
        'Each `04_groups/K3_report.pdf` is the 11-page report (page 4 includes the fitted M5 weights; page 11 the group distribution '
        'across chronologically ordered sessions). Inputs are those of '
        '`sliding_window_pattern_exploration_zero_anchored_rowl2_kmeans_five_features_m5_6mice`; the 128 version3 sessions keep '
        'their version3 groups in every variant (`00_selection/version3_group_check.csv`).\n')
    files = {str(p.relative_to(staging)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(staging.rglob('*')) if p.is_file()}
    (staging/'completion.json').write_text(json.dumps(dict(pdf_pages=pdfs, sha256=files), indent=2) + '\n')
    staging.rename(args.out)
    print(f'Done: {args.out}')
