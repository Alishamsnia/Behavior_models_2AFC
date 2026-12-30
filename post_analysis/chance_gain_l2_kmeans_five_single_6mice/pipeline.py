"""Five single-model gains over chance, six-mouse unit-L2 K-means: inputs and the K2-K5 reports.

    python -B -m post_analysis.chance_gain_l2_kmeans_five_single_6mice --dry-run --raw-root derived_behavior_csv/20261208
    python -B -m post_analysis.chance_gain_l2_kmeans_five_single_6mice --raw-root derived_behavior_csv/20261208 [--jobs 4]

Output: pooled/clustering/sliding_window_pattern_exploration_chance_anchored_rowl2_kmeans_five_single_models_6mice/
(built in a '.staging' sibling and renamed only when complete; an existing output folder is never overwritten).
Same folder layout and K-folder files as the five-feature six-mouse run (version3 K-folders without the
sequence_performance supplement); the version3 gain check is replaced by the Figure-25 NLL check.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import json
from pathlib import Path

import numpy as np
import pandas as pd

from post_analysis.cluster_report_pages import runs
from post_analysis.m5_unit_l2_kmeans_five_features_6mice.data import raw_behavior
from post_analysis.m5_unit_l2_kmeans_five_features_6mice.pipeline import completion
from post_analysis.zero_anchored_ward import behavior
from . import core, data, report

FOLDERS = ('01_clustering_input', '02_cluster_labels', '05_cluster_tables', '06_audit')


def inputs(results, raw_root, out, dry_run=False):
    raw, gains, trials, pred_audit, paired_audit, paired, sources = data.collect(results)
    trials, rt_audit, raw_sources = raw_behavior(trials, raw_root)
    sources.update(raw_sources)
    forced = {m: int(raw[f'forced__{m}'].sum()) for m in core.MODELS}
    print(f'Windows whose winner is forced (best training NLL, not converged; kept as in Figure 25): {forced}', flush=True)
    geom = core.normalize(gains)
    labels = {k: core.full_labels(geom, k) for k in core.REPORT_K}
    for k, lab in labels.items():
        if sorted(np.unique(lab[lab > 0])) != list(range(1, k+1)):
            raise RuntimeError(f'K={k}: empty cluster')
        print(f'K={k}: ' + ', '.join(f'C{c} n={int(np.sum(lab == c))}' for c in range(1, k+1)), flush=True)
    negative = dict(zip(core.FEATURES, np.sum(gains < 0, axis=0).tolist()))
    print(f'Sessions: {len(raw)}; unresolved (all five gains <= 0): {int((~geom.eligible).sum())}; '
          f'negative gains (clamped to 0) per feature: {negative}', flush=True)
    print('Median gain over chance (nats/trial): '
          + ', '.join(f'{f} {np.median(gains[:, j]):.4f}' for j, f in enumerate(core.FEATURES)), flush=True)
    # Page 4 needs the 22 Figure-25 models for every session; the five gain inputs must match them exactly.
    nll_all = runs.model_nll.aligned(raw, registry=report.REGISTRY)
    ids = [report.REGISTRY.by_directory[m] for m in core.MODELS]
    np.testing.assert_allclose(nll_all[ids].to_numpy(), raw[[f'nll__{m}' for m in core.MODELS]].to_numpy(), atol=1e-12, rtol=0)
    print('Figure-25 (6 mice, 22 models) per-session NLLs: reproduced and consistent with the gain inputs', flush=True)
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
    raw.loc[~geom.eligible, data.IDS].assign(cluster_label=0, reason='All five positive gains are zero').to_csv(
        src/'unresolved_sessions.csv', index=False)
    pd.DataFrame(dict(feature=core.FEATURES, label=core.LABELS, formula=core.FORMULAS, single_model=core.MODELS,
                      model_label=core.SHORT, reference='ln 2 (random choice)', raw_units='nats/trial',
                      clustering_units='dimensionless (unit L2)',
                      negative_clamped_count=np.sum(gains < 0, axis=0))).to_csv(src/'feature_manifest.csv', index=False)
    pd.concat([raw[data.IDS].assign(variant=report.NAME, K=k, cluster_label=lab) for k, lab in labels.items()],
              ignore_index=True).to_csv(out/'selected_session_clusters.csv', index=False)
    trials.to_csv(audit/'reaction_time_trials.csv', index=False)
    pred_audit.to_csv(audit/'prediction_input_audit.csv', index=False)
    paired_audit.to_csv(audit/'paired_test_trial_audit.csv', index=False)
    paired.to_csv(audit/'paired_test_trial_losses.csv', index=False)
    rt_audit.to_csv(tables/'reaction_time_input_audit.csv', index=False)
    observed.to_csv(tables/'observed_session_metrics.csv', index=False)
    (audit/'input_sources_sha256.json').write_text(json.dumps(sources, indent=2) + '\n')
    protocol = dict(
        name=report.NAME, features=list(core.FEATURES), formulas=list(core.FORMULAS),
        single_models=dict(zip(core.FEATURES, core.MODELS)), model_labels=dict(zip(core.FEATURES, core.SHORT)),
        reference='ln 2 = held-out NLL of a random choice (P = 0.5 on every trial)',
        cohort=data.COUNTS, n_sessions=len(raw), n_unresolved=int((~geom.eligible).sum()),
        n_common_evaluated_test_trials=int(paired.common_evaluated.sum()),
        normalization=dict(clamp='max(0, signed gain)', column_scale='None (all coordinates in nats/trial)',
                           row_scale='g+ / sqrt(sum(g+**2) + epsilon**2)', epsilon=core.EPSILON),
        clustering=dict(method='sklearn KMeans (Lloyd) on unit-L2 vectors', n_init=core.N_INIT, random_state=core.SEED,
                        reported_K=list(core.REPORT_K),
                        report_numbering='C1 = highest median signed sensory gain, descending (as the version3 reports)'),
        page4_models=dict(registry='extra_tools/fig25_pooled_6mice.py (22 models)', selected=list(report.REGISTRY.selected)),
        scores='ln 2 minus the mean paired test-choice NLL of each single model on the common five-model evaluated mask',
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
