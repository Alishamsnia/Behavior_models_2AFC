"""Seven-gain (four mechanisms + internal bias + short and long lapse), six-mouse unit-L2 K-means: inputs and the K2-K5 reports.

    python -B -m post_analysis.m5_unit_l2_kmeans_seven_features_6mice --dry-run      # load + check only, writes nothing
    python -B -m post_analysis.m5_unit_l2_kmeans_seven_features_6mice [--jobs 4]     # build everything

Same as post_analysis.m5_unit_l2_kmeans_five_features_6mice with two more gains; the five gains of that run
are reproduced (five_feature_check) unless the eight-model common trial mask dropped trials.

Output: pooled/clustering/sliding_window_pattern_exploration_zero_anchored_rowl2_kmeans_seven_features_m5_6mice/
(built in a '.staging' sibling and renamed only when complete; an existing output folder is never overwritten).

Only what the K-reports need is produced (no K diagnostics, sensitivity, follow-up or block-age folders):
  01_clustering_input/  window metrics, signed / positive / unit-L2 gains, clustering matrix, feature manifest
  02_cluster_labels/    protocol.json
  04_clusters_K{2..5}/  the 10-page K-report, every page as its own PDF, the SD variant of page 7,
                        K*_updated_pages_5_to_8.pdf, the Illustrator copy of page 4, ILLUSTRATOR_README.md
                        (exactly the files of the version3 K-folders, except the sequence_performance supplement)
  05_cluster_tables/    observed session metrics and the per-K report tables (same names as version3)
  06_audit/             trial-level inputs and audits, the check against the version3 gains
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from pypdf import PdfReader

from post_analysis.cluster_report_pages import runs
from post_analysis.m5_unit_l2_kmeans import core as four
from .data import raw_behavior
from post_analysis.zero_anchored_ward import behavior
from . import core, data, report

VERSION3 = runs.CLUSTERING/'version3'/'sliding_window_pattern_exploration_zero_anchored_rowl2_kmeans_four_features_m5'
REPORT_PAGES = 11                       # the version3 10 pages + page 11 (strategy distribution by session index)
EXTRA_FILES = {'11_strategy.pdf'}
FOLDERS = ('01_clustering_input', '02_cluster_labels', '05_cluster_tables', '06_audit')


def version3_check(raw, gains, paired_audit):
    """The four version3 gains must be reproduced on the 128 version3 sessions, unless the eight-model
    common trial mask (now also requiring the kappa = 1 and lapse-removed models) dropped trials in that session."""
    old = pd.read_csv(VERSION3/'01_clustering_input/signed_feature_values.csv')
    old_counts = (pd.read_csv(VERSION3/'06_audit/paired_test_trial_audit.csv')
                  .drop_duplicates(data.IDS)[data.IDS + ['common_evaluated']])
    new = pd.DataFrame(gains, columns=core.FEATURES).assign(**{c: raw[c] for c in data.IDS})
    new_counts = paired_audit.drop_duplicates(data.IDS)[data.IDS + ['common_evaluated']]
    keys = ['subject', 'session_id']
    merged = (old.merge(new, on=keys, suffixes=('_v3', ''), validate='one_to_one')
              .merge(old_counts[keys + ['common_evaluated']], on=keys).rename(columns={'common_evaluated': 'common_trials_v3'})
              .merge(new_counts[keys + ['common_evaluated']], on=keys).rename(columns={'common_evaluated': 'common_trials'}))
    if len(merged) != len(old):
        raise RuntimeError(f'Only {len(merged)} of the {len(old)} version3 sessions were found in this run')
    merged['max_abs_difference'] = np.max(np.abs(merged[[f'{f}_v3' for f in four.FEATURES]].to_numpy()
                                                 - merged[list(four.FEATURES)].to_numpy()), axis=1)
    merged['same_trials'] = merged.common_trials.eq(merged.common_trials_v3)
    bad = merged[merged.same_trials & merged.max_abs_difference.gt(1e-12)]
    if len(bad):
        raise RuntimeError(f'{len(bad)} sessions with unchanged trials have different gains from version3:\n{bad[keys]}')
    print(f'Version3 check: {len(merged)} sessions; {int((~merged.same_trials).sum())} with fewer common trials '
          f'(eight-model mask); max |difference| {merged.max_abs_difference.max():.3g} nats/trial', flush=True)
    return merged[keys + ['window_id', 'common_trials_v3', 'common_trials', 'same_trials', 'max_abs_difference']]


FIVE = runs.CLUSTERING/'sliding_window_pattern_exploration_zero_anchored_rowl2_kmeans_five_features_m5_6mice'
FIVE_FEATURES = core.FEATURES[:5]


def five_feature_check(raw, gains, paired_audit):
    """The five gains of the five-feature run must be reproduced on every clustered session, unless the eight-model
    common trial mask dropped trials in that session."""
    old = pd.read_csv(FIVE/'01_clustering_input/signed_feature_values.csv')
    old_counts = pd.read_csv(FIVE/'06_audit/paired_test_trial_audit.csv').drop_duplicates(data.IDS)
    new = pd.DataFrame(gains, columns=core.FEATURES).assign(**{c: raw[c] for c in data.IDS})
    new_counts = paired_audit.drop_duplicates(data.IDS)
    keys = ['subject', 'session_id']
    merged = (old.merge(new, on=keys, suffixes=('_five', ''), validate='one_to_one')
              .merge(old_counts[keys + ['common_evaluated']], on=keys).rename(columns={'common_evaluated': 'common_trials_five'})
              .merge(new_counts[keys + ['common_evaluated']], on=keys).rename(columns={'common_evaluated': 'common_trials'}))
    if len(merged) != len(raw) or len(old) - len(merged) != len(data.EXCLUDED):
        raise RuntimeError(f'{len(merged)} of the {len(old)} five-feature sessions matched ({len(data.EXCLUDED)} excluded)')
    merged['max_abs_difference'] = np.max(np.abs(merged[[f'{f}_five' for f in FIVE_FEATURES]].to_numpy()
                                                 - merged[list(FIVE_FEATURES)].to_numpy()), axis=1)
    merged['same_trials'] = merged.common_trials.eq(merged.common_trials_five)
    bad = merged[merged.same_trials & merged.max_abs_difference.gt(1e-12)]
    if len(bad):
        raise RuntimeError(f'{len(bad)} sessions with unchanged trials have different gains from the five-feature run:\n{bad[keys]}')
    print(f'Five-feature check: {len(merged)} sessions; {int((~merged.same_trials).sum())} with fewer common trials '
          f'(eight-model mask); max |difference| {merged.max_abs_difference.max():.3g} nats/trial', flush=True)
    return merged[keys + ['window_id', 'common_trials_five', 'common_trials', 'same_trials', 'max_abs_difference']]


def inputs(results, raw_root, out, dry_run=False):
    raw, gains, trials, pred_audit, paired_audit, paired, sources = data.collect(results)
    trials, rt_audit, raw_sources = raw_behavior(trials, raw_root)
    sources.update(raw_sources)
    check = version3_check(raw, gains, paired_audit)
    check5 = five_feature_check(raw, gains, paired_audit)
    geom = core.normalize(gains)
    labels = {k: core.full_labels(geom, k) for k in core.REPORT_K}
    for k, lab in labels.items():
        if sorted(np.unique(lab[lab > 0])) != list(range(1, k+1)):
            raise RuntimeError(f'K={k}: empty cluster')
        print(f'K={k}: ' + ', '.join(f'C{c} n={int(np.sum(lab == c))}' for c in range(1, k+1)), flush=True)
    print(f'Sessions: {len(raw)}; unresolved (all seven gains <= 0): {int((~geom.eligible).sum())}; negative gains '
          f'(clamped to 0): ' + ', '.join(f'{f} {int(np.sum(gains[:, j] < 0))}' for j, f in enumerate(core.FEATURES)), flush=True)
    # Page 4 needs the 24 models for every session; the 22 Figure-25 ones are checked against the 6-mouse Figure-25 table.
    table24 = report.session_nll()
    nll_all = runs.model_nll.aligned(raw, table=table24, registry=report.REGISTRY)
    ids = [report.REGISTRY.by_directory[m] for m in core.MODELS]
    np.testing.assert_allclose(nll_all[ids].to_numpy(), raw[[f'nll__{m}' for m in core.MODELS]].to_numpy(), atol=1e-12, rtol=0)
    print('Figure-25 (6 mice, 22 models) + 2 lapse-removed models per-session NLLs: reproduced and consistent with the gain inputs', flush=True)
    observed = behavior.interpretation_metrics(trials)
    if dry_run:
        return None

    for folder in FOLDERS:
        (out/folder).mkdir(parents=True)
    src, audit, tables = out/'01_clustering_input', out/'06_audit', out/'05_cluster_tables'
    for name, values in [('signed_feature_values', gains), ('positive_feature_values', geom.positive),
                         ('normalized_feature_values', geom.z)]:
        pd.concat([raw[data.IDS], pd.DataFrame(values, columns=core.FEATURES)], axis=1).to_csv(src/f'{name}.csv', index=False)
    raw.to_csv(src/'window_metrics_parameters.csv', index=False)
    np.save(src/'clustering_matrix.npy', geom.z)
    raw[data.IDS].assign(pre_l2_norm=geom.norm, final_l2_norm=np.linalg.norm(geom.z, axis=1), eligible=geom.eligible,
                         positive_coordinate_count=np.sum(geom.positive > 0, axis=1), theta_rad=geom.theta,
                         off_plane_share=geom.off_plane_share).to_csv(src/'session_normalization_audit.csv', index=False)
    raw.loc[~geom.eligible, data.IDS].assign(cluster_label=0, reason='All seven positive gains are zero').to_csv(
        src/'unresolved_sessions.csv', index=False)
    pd.DataFrame(dict(feature=core.FEATURES, label=core.LABELS, formula=core.FORMULAS, reduced_model=core.REDUCED,
                      full_model=core.FULL, raw_units='nats/trial', clustering_units='dimensionless (unit L2)',
                      negative_clamped_count=np.sum(gains < 0, axis=0))).to_csv(src/'feature_manifest.csv', index=False)
    pd.concat([raw[data.IDS].assign(variant=report.NAME, K=k, cluster_label=lab) for k, lab in labels.items()],
              ignore_index=True).to_csv(out/'selected_session_clusters.csv', index=False)
    trials.to_csv(audit/'reaction_time_trials.csv', index=False)
    pred_audit.to_csv(audit/'prediction_input_audit.csv', index=False)
    paired_audit.to_csv(audit/'paired_test_trial_audit.csv', index=False)
    paired.to_csv(audit/'paired_test_trial_losses.csv', index=False)
    check.to_csv(audit/'version3_gain_check.csv', index=False)
    check5.to_csv(audit/'five_feature_gain_check.csv', index=False)
    report.reference_table(table24).to_csv(audit/report.REFERENCE, index=False)
    rt_audit.to_csv(tables/'reaction_time_input_audit.csv', index=False)
    observed.to_csv(tables/'observed_session_metrics.csv', index=False)
    (audit/'input_sources_sha256.json').write_text(json.dumps(sources, indent=2) + '\n')
    protocol = dict(
        name=report.NAME, features=list(core.FEATURES), formulas=list(core.FORMULAS),
        full_model=core.FULL, reduced_models=dict(zip(core.FEATURES, core.REDUCED)),
        internal_bias='L(full M5 with kappa fixed to 1, i.e. no internal bias) - L(full M5)',
        short_lapse='L(full M5 with the short lapse removed, ell_short = 0) - L(full M5)',
        long_lapse='L(full M5 with the long lapse removed, ell_long = 0) - L(full M5)',
        cohort=data.SESSIONS, windows_per_mouse=data.COUNTS,
        excluded_windows=[dict(subject=m, window_id=w, reason=why) for (m, w), why in data.EXCLUDED.items()],
        n_sessions=len(raw), n_unresolved=int((~geom.eligible).sum()),
        n_common_evaluated_test_trials=int(paired.common_evaluated.sum()),
        normalization=dict(clamp='max(0, signed gain)', column_scale='None (all coordinates in nats/trial)',
                           row_scale='g+ / sqrt(sum(g+**2) + epsilon**2)', epsilon=core.EPSILON),
        clustering=dict(method='sklearn KMeans (Lloyd) on unit-L2 vectors', n_init=core.N_INIT, random_state=core.SEED,
                        reported_K=list(core.REPORT_K),
                        report_numbering='C1 = highest median signed sensory gain, descending (as the version3 reports)'),
        page4_models=dict(registry='extra_tools/fig25_pooled_6mice.py (22 models) + the no_short_lapse and no_long_lapse full M5 models', selected=list(report.REGISTRY.selected)),
        scores='Mean paired test-choice NLL of the reduced model minus the full model on the common eight-model evaluated mask',
        not_produced='K-selection diagnostics, sensitivity, hypothesis follow-up, strategy-angle, block-age and '
                     'sequence_performance supplement folders')
    (out/'02_cluster_labels/protocol.json').write_text(json.dumps(protocol, indent=2, default=str) + '\n')
    return protocol


def render_k(out, k):
    from post_analysis.cluster_report_pages import render
    run = report.build(out)
    dest = out/f'04_clusters_K{k}'
    tables, methods = render.render(run, k, dest)
    render.write_tables(tables, methods, k, out/'05_cluster_tables')
    return k


def completion(out):
    pdfs = {str(p.relative_to(out)): len(PdfReader(p).pages) for p in sorted(out.rglob('*.pdf'))}
    for k in core.REPORT_K:
        if pdfs.get(f'04_clusters_K{k}/K{k}_report.pdf') != REPORT_PAGES:
            raise RuntimeError(f'K{k}_report.pdf: expected {REPORT_PAGES} pages, found {pdfs.get(f"04_clusters_K{k}/K{k}_report.pdf")}')
        expected = {p.name.replace(f'K{k}_', '') for p in (VERSION3/f'04_clusters_K{k}').iterdir() if p.is_file()} | EXTRA_FILES
        made = {p.name.replace(f'K{k}_', '') for p in (out/f'04_clusters_K{k}').iterdir() if p.is_file()}
        if expected != made:
            raise RuntimeError(f'K{k}: files differ from version3: missing {expected - made}, extra {made - expected}')
    files = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob('*')) if p.is_file()}
    (out/'completion.json').write_text(json.dumps(dict(pdf_pages=pdfs, sha256=files), indent=2) + '\n')


def render_all(out, jobs):
    # 'spawn', not fork: the parent may have run multithreaded K-means (OpenMP); forked children deadlock in it.
    with ProcessPoolExecutor(max_workers=max(1, min(jobs, len(core.REPORT_K))),
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        for k in pool.map(render_k, [out]*len(core.REPORT_K), core.REPORT_K):
            print(f'Rendered K{k} report', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results-root', type=Path, default=data.RESULTS)
    parser.add_argument('--raw-root', type=Path, default=data.RAW_ROOT)
    parser.add_argument('--out', type=Path, default=report.DEFAULT_OUT)
    parser.add_argument('--jobs', type=int, default=4, help='K-reports rendered in parallel (one process per K)')
    parser.add_argument('--dry-run', action='store_true', help='load, audit and cluster; write nothing')
    parser.add_argument('--rerender-reports', action='store_true',
                        help='re-render the K-reports of the finished output folder in place from its saved inputs')
    parser.add_argument('--resume', action='store_true',
                        help="render the K-reports from an existing '.staging' folder whose inputs are complete")
    args = parser.parse_args()
    if args.dry_run:
        inputs(args.results_root, args.raw_root, None, dry_run=True)
        print('Dry run complete: nothing written.')
        return
    if args.rerender_reports:
        if not (args.out/'completion.json').exists():
            raise SystemExit(f'{args.out} is not a finished run')
        render_all(args.out, args.jobs)
        completion(args.out)
        print(f'Re-rendered K-reports: {args.out}')
        return
    if args.out.exists():
        raise SystemExit(f'{args.out} exists; move or delete it first (nothing is overwritten).')
    staging = args.out.with_name(args.out.name + '.staging')
    if args.resume:
        needed = [staging/f for f in FOLDERS] + [staging/'selected_session_clusters.csv', staging/'02_cluster_labels/protocol.json']
        if not all(p.exists() for p in needed):
            raise SystemExit(f'{staging}: inputs are incomplete; run without --resume')
        if any(staging.glob('04_clusters_K*')):
            raise SystemExit(f'{staging}: K-folders already exist; delete them first')
        print(f'Resuming from the saved inputs in {staging}', flush=True)
    else:
        if staging.exists():
            raise SystemExit(f'{staging} exists (an interrupted run?); delete it or use --resume.')
        staging.mkdir(parents=True)
        inputs(args.results_root, args.raw_root, staging)
    render_all(staging, args.jobs)
    completion(staging)
    staging.rename(args.out)
    print(f'Done: {args.out}')
