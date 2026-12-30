"""Replay the saved Ward reports with clusters displayed by mean sensory gain."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
from pypdf import PdfReader
from threadpoolctl import threadpool_limits

from . import core, data, followup, pipeline, plots, sequences

ORIGINAL_COLORS = tuple(plots.COLORS)
REPORT_DIR = 'reports_sensory_ordered'
INPUT = '01_clustering_input'
TABLES = '05_cluster_tables'
AUDIT = '06_audit'
FEATURES = list(core.FEATURES)
KEYS = data.IDS
FOLLOWUP = '07_hypothesis_followup'
FIGURE_TYPES = {'.pdf', '.png', '.svg'}


def cluster_order(raw, labels):
    """One session, one vote. Break exact ties with the original cluster label."""
    joined = labels.merge(raw[KEYS + ['sensory']], on=KEYS, how='left', validate='many_to_one')
    if joined.sensory.isna().any() or labels.duplicated(['K', *KEYS]).any():
        raise ValueError('Saved session labels and sensory inputs do not match')
    rows = []
    for k, partition in joined.groupby('K', sort=True):
        summary = partition.loc[partition.cluster_label.gt(0)].groupby('cluster_label').sensory.agg(['mean', 'size'])
        if list(summary.index) != list(range(1, int(k)+1)):
            raise ValueError(f'Invalid original labels for K={k}')
        summary = summary.sort_values(['mean', 'cluster_label'], ascending=[False, True])
        for rank, (original, row) in enumerate(summary.iterrows(), 1):
            rows.append(dict(K=int(k), display_cluster=rank, original_cluster=int(original),
                             mean_signed_sensory_nats_per_trial=float(row['mean']), n_sessions=int(row['size'])))
    return pd.DataFrame(rows)


def relabel(frame, mapping):
    if 'cluster_label' not in frame:
        raise ValueError('Missing cluster label in saved report data')
    mapped = frame.cluster_label.map(mapping)
    if mapped.isna().any():
        raise ValueError('Saved report data contain unknown cluster labels')
    return frame.assign(cluster_label=mapped.astype(int))


def verify_cached_inputs(source, labels, ks):
    """Cross-check the published files and session identity attached to every event."""
    expected = json.loads((source/'completion.json').read_text())['sha256']
    files = [source/'selected_session_clusters.csv', source/AUDIT/'reaction_time_trials.csv',
             source/TABLES/'observed_session_metrics.csv']
    files.extend((source/INPUT/name) for name in (
        'signed_feature_values.csv', 'positive_feature_values.csv', 'column_scaled_feature_values.csv',
        'window_metrics_parameters.csv', 'session_normalization_audit.csv', 'feature_scaling.csv',
        'clustering_matrix.npy', 'ward_linkage.npy'))
    for k in ks:
        old = labels.loc[labels.K.eq(k)].set_index(core.KEYS).cluster_label
        seq = source/f'04_clusters_K{k}/sequence_performance'
        events = list((source/TABLES).glob(f'K{k}_choice_*_events.csv'))
        events.extend(seq.glob('*_window_events.csv'))
        if seq.is_dir():
            files.append(seq/'session_input_audit.csv')
        if k==3:
            events.extend((source/FOLLOWUP/'tables').glob('*_session_estimates.csv'))
            if (source/FOLLOWUP).is_dir():
                files.append(source/FOLLOWUP/'analysis_manifest.json')
        for path in events:
            table = pd.read_csv(path, usecols=core.KEYS+['cluster_label'])
            sessions = pd.MultiIndex.from_frame(table[core.KEYS])
            np.testing.assert_array_equal(old.reindex(sessions).to_numpy(), table.cluster_label.to_numpy(),
                                          err_msg=str(path))
        files.extend(events)
    for path in files:
        relative = str(path.relative_to(source))
        if expected.get(relative) != data.sha(path):
            raise ValueError(f'Cached report input differs from the published run: {relative}')
    return len(files)


def publish_rt_tables(source, stage, order):
    """Keep the companion RT statistics in display-label order."""
    destination = stage/TABLES
    destination.mkdir(exist_ok=True)
    expected = json.loads((source/'completion.json').read_text())['sha256']
    for k in sorted(order.K.unique()):
        ranked = order.loc[order.K.eq(k)]
        mapping = dict(zip(ranked.original_cluster, ranked.display_cluster, strict=True))
        for path in (source/TABLES).glob(f'K{k}_rt_*.csv'):
            if expected.get(str(path.relative_to(source))) != data.sha(path):
                raise ValueError(f'Cached RT table differs from the published run: {path}')
            table = pd.read_csv(path, float_precision='round_trip')
            if {'cluster_a','cluster_b'}.issubset(table.columns):
                a, b = table.cluster_a.map(mapping), table.cluster_b.map(mapping)
                if a.isna().any() or b.isna().any():
                    raise ValueError(f'Unknown cluster in {path}')
                reversed_pair = a.gt(b)
                table['cluster_a'], table['cluster_b'] = a.where(~reversed_pair,b), b.where(~reversed_pair,a)
                if {'n_a','n_b'}.issubset(table.columns):
                    n_a, n_b = table.n_a.copy(), table.n_b.copy()
                    table['n_a'], table['n_b'] = n_a.where(~reversed_pair,n_b), n_b.where(~reversed_pair,n_a)
                for field in ('delta_s','t'):
                    if field in table:
                        table.loc[reversed_pair,field] = -table.loc[reversed_pair,field]
            elif 'cluster_label' in table:
                table = relabel(table,mapping)
            else:
                continue
            table.to_csv(destination/path.name,index=False)


def panel_inputs(source, k, order):
    displayed = order.loc[order.K.eq(k)].sort_values('display_cluster')
    mapping = {0: 0, **dict(zip(displayed.original_cluster, displayed.display_cluster, strict=True))}
    old = pd.read_csv(source/'selected_session_clusters.csv')
    old = old[old.K.eq(k)].reset_index(drop=True)
    labels = relabel(old, mapping)
    labels['original_cluster_label'] = old.cluster_label
    restored = labels.cluster_label.map({rank: original for original, rank in mapping.items()})
    np.testing.assert_array_equal(restored, old.cluster_label)
    plots.COLORS[:] = [ORIGINAL_COLORS[i-1] for i in displayed.original_cluster] + list(ORIGINAL_COLORS[k:])
    return labels, mapping


def render_k(source, stage, k, order):
    with threadpool_limits(limits=1):
        labels, mapping = panel_inputs(source, k, order)
        raw = pd.read_csv(source/INPUT/'window_metrics_parameters.csv', float_precision='round_trip')
        signed = pd.read_csv(source/INPUT/'signed_feature_values.csv', float_precision='round_trip')
        pd.testing.assert_frame_equal(raw[KEYS], signed[KEYS])
        pd.testing.assert_frame_equal(raw[KEYS], labels[KEYS])
        gains = signed[FEATURES].to_numpy()
        rows = pd.read_csv(source/INPUT/'session_normalization_audit.csv', float_precision='round_trip')
        pd.testing.assert_frame_equal(raw[KEYS], rows[KEYS])
        positive = pd.read_csv(source/INPUT/'positive_feature_values.csv', float_precision='round_trip')
        scaled = pd.read_csv(source/INPUT/'column_scaled_feature_values.csv', float_precision='round_trip')
        for frame in (positive, scaled):
            pd.testing.assert_frame_equal(raw[KEYS], frame[KEYS])
        scale = pd.read_csv(source/INPUT/'feature_scaling.csv').set_index('feature').loc[FEATURES, 'denominator']
        geom = core.Geometry(positive=positive[FEATURES].to_numpy(), scale=scale.to_numpy(),
                             scaled=scaled[FEATURES].to_numpy(), norm=rows.pre_l2_norm.to_numpy(),
                             z=np.load(source/INPUT/'clustering_matrix.npy'),
                             eligible=data.binary_flags(rows.eligible).to_numpy())
        if geom.z.shape != gains.shape:
            raise ValueError('Frozen normalized matrix has an unexpected shape')
        tree = np.load(source/INPUT/'ward_linkage.npy')
        trials = pd.read_csv(source/AUDIT/'reaction_time_trials.csv', float_precision='round_trip')
        for name in ('model_evaluated', 'negative_lick', 'latency_eligible', 'choice_eligible', 'is_rare'):
            trials[name] = data.binary_flags(trials[name])
        observed = pd.read_csv(source/TABLES/'observed_session_metrics.csv', float_precision='round_trip')
        events = tuple(relabel(pd.read_csv(source/TABLES/f'K{k}_choice_{kind}_events.csv',
                                           float_precision='round_trip'), mapping) for kind in ('transition', 'rare'))
        # Each worker uses its own table area. Only the report figures leave that area.
        with tempfile.TemporaryDirectory(prefix=f'k{k}_', dir=stage) as scratch:
            scratch = Path(scratch)
            (scratch/TABLES).mkdir()
            pipeline.report(raw,gains,geom,tree,labels,trials,observed,scratch,
                            sensory_order=True,saved_events={k: events})
            dest = stage/f'04_clusters_K{k}'
            (scratch/dest.name).rename(dest)

        original_seq = source/dest.name/'sequence_performance'
        if original_seq.is_dir():
            seq_events = {name: relabel(pd.read_csv(original_seq/filename, float_precision='round_trip'), mapping)
                          for name, filename in [('E','common_outcome_window_events.csv'),
                                                 ('F','rare_sequence_window_events.csv')]}
            audit = pd.read_csv(original_seq/'session_input_audit.csv')
            sequences.run(None, labels, dest/'sequence_performance', saved_events=(seq_events,audit))
        return k


def render_followup(source, stage, order):
    with threadpool_limits(limits=1):
        labels, mapping = panel_inputs(source, 3, order)
        original = source/FOLLOWUP
        estimates = {}
        for path in (original/'tables').glob('*_session_estimates.csv'):
            key = path.name.removesuffix('_session_estimates.csv')
            estimates[key] = relabel(pd.read_csv(path, float_precision='round_trip'), mapping)
        estimates['block_age']['interval_supported'] = data.binary_flags(estimates['block_age'].interval_supported)
        n_trials = json.loads((original/'analysis_manifest.json').read_text())['n_trials']
        followup.render(estimates, labels, stage/FOLLOWUP, n_trials=n_trials)
    return FOLLOWUP


def validate_figures(source, stage, folders):
    summary = {}
    for folder in folders:
        for old in sorted((source/folder).rglob('*')):
            if not old.is_file() or old.suffix.lower() not in FIGURE_TYPES:
                continue
            relative = old.relative_to(source)
            new = stage/relative
            if not new.is_file() or new.stat().st_size == 0:
                raise ValueError(f'Missing reordered figure: {relative}')
            if new.suffix == '.pdf':
                old_pages, new_pages = PdfReader(old).pages, PdfReader(new).pages
                if len(old_pages) != len(new_pages):
                    raise ValueError(f'Page count changed: {relative}')
                for before, after in zip(old_pages,new_pages,strict=True):
                    np.testing.assert_allclose(
                        [float(after.mediabox.width), float(after.mediabox.height)],
                        [float(before.mediabox.width), float(before.mediabox.height)],
                        rtol=0, atol=.01, err_msg=str(relative))
                summary[str(relative)] = len(new_pages)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    if args.workers < 1:
        parser.error('--workers must be positive')
    published = source/REPORT_DIR
    if published.exists() or published.is_symlink():
        parser.error(f'Destination exists: {published}')
    if not json.loads((source/'completion.json').read_text()).get('complete'):
        parser.error('The source run must be complete')
    raw = pd.read_csv(source/INPUT/'signed_feature_values.csv', float_precision='round_trip')
    labels = pd.read_csv(source/'selected_session_clusters.csv')
    order = cluster_order(raw,labels)
    ks = sorted(int(k) for k in order.K.unique())
    verified_inputs = verify_cached_inputs(source, labels, ks)
    folders = [f'04_clusters_K{k}' for k in ks]
    if (source/FOLLOWUP).is_dir():
        folders.append(FOLLOWUP)
    stage = Path(tempfile.mkdtemp(prefix=f'.{REPORT_DIR}.staging_', dir=source))
    print('STAGING', stage, flush=True)
    try:
        order.to_csv(stage/'cluster_display_order.csv', index=False)
        display = []
        for k in ks:
            relabeled, _ = panel_inputs(source,k,order)
            display.append(relabeled)
        pd.concat(display).to_csv(stage/'session_display_labels.csv',index=False)
        with ProcessPoolExecutor(max_workers=min(args.workers,len(folders))) as pool:
            jobs = [pool.submit(render_k,source,stage,k,order) for k in ks]
            if FOLLOWUP in folders:
                jobs.append(pool.submit(render_followup,source,stage,order))
            for job in as_completed(jobs):
                print('RENDERED',job.result(),flush=True)
        pdfs = validate_figures(source,stage,folders)
        publish_rt_tables(source,stage,order)
        (stage/'README.md').write_text(
            '# Reports ordered by mean sensory gain\n\n'
            'For each K, C1 is the highest mean signed sensory gain, then C2, etc. '
            'The ranking gives each held-out session equal weight and uses the saved pre-normalization sensory NLL gain. '
            'Ties are ordered by the original cluster ID. Colors retain the original cluster identity within each K. '
            'See `cluster_display_order.csv` for the rank, original ID, mean, and number of sessions, and '
            '`session_display_labels.csv` for the session crosswalk. Label 0 remains unresolved.\n\n'
            'The fingerprint pages retain their original equal-mouse summaries, which can differ from the '
            'session-weighted means used for ordering. The RT tables are in display-label order.\n\n'
            'The original Ward memberships, gains, and linkage were read from the completed run. '
            'These are presentation copies of the main, sequence, and behavioral follow-up reports. '
            'For normalization, clustering, and sensitivity diagnostics, see the original run directory.\n')
        pipeline.json_write(stage/'completion.json',dict(complete=True,partitions=ks,pdf_pages=pdfs,
                                                        verified_source_files=verified_inputs))
        if published.exists() or published.is_symlink():
            raise FileExistsError(published)
        stage.rename(published)
        print('PUBLISHED',published,flush=True)
    except BaseException:
        print('Unpublished files retained at',stage,flush=True)
        raise


if __name__ == '__main__':
    main()
