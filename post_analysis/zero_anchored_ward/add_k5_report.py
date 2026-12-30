"""Add a K5 core report from a completed analysis's saved Ward partition.

Run: python -m post_analysis.zero_anchored_ward.add_k5_report
"""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
from pypdf import PdfReader
from threadpoolctl import threadpool_limits

from . import core, data
from .pipeline import DEFAULT_OUT, report, json_write


def add_report(out):
    out = Path(out).resolve()
    completion = json.loads((out/'completion.json').read_text())
    if not completion.get('complete'):
        raise ValueError('Requires a completed analysis')
    if (out/'04_clusters_K5').exists():
        raise ValueError('K5 report already exists')
    before = {str(p.relative_to(out)): data.sha(p) for p in out.rglob('*') if p.is_file()}
    for name, expected in completion['sha256'].items():
        if data.sha(out/name) != expected:
            raise ValueError('Published output changed: '+name)
    raw = pd.read_csv(out/'01_clustering_input/window_metrics_parameters.csv')
    signed = pd.read_csv(out/'01_clustering_input/signed_feature_values.csv')
    pd.testing.assert_frame_equal(raw[data.IDS], signed[data.IDS])
    gains = signed[list(core.FEATURES)].to_numpy()
    geom = core.normalize(gains)
    np.testing.assert_allclose(geom.z, np.load(out/'01_clustering_input/clustering_matrix.npy'), atol=1e-12)
    tree = np.load(out/'01_clustering_input/ward_linkage.npy')
    candidates = pd.read_csv(out/'02_cluster_labels/all_candidate_labels.csv')
    ll = candidates[candidates.K.eq(5)].reset_index(drop=True)
    pd.testing.assert_frame_equal(raw[data.IDS], ll[data.IDS])
    expected = np.zeros(len(raw), dtype=int)
    expected[geom.eligible] = core.partition(tree, 5)
    np.testing.assert_array_equal(ll.cluster_label, expected)
    labels = pd.read_csv(out/'selected_session_clusters.csv')
    ll['variant'] = labels.variant.iloc[0]
    ll = ll[labels.columns]
    if labels.K.eq(5).any():
        raise ValueError('K5 labels already present')
    trials = pd.read_csv(out/'06_audit/reaction_time_trials.csv')
    for column in ['model_evaluated', 'negative_lick', 'latency_eligible', 'choice_eligible', 'is_rare']:
        trials[column] = data.binary_flags(trials[column])
    observed = pd.read_csv(out/'05_cluster_tables/observed_session_metrics.csv')
    stage = Path(tempfile.mkdtemp(prefix='ward_k5_', dir=out.parent))
    tables = stage/'05_cluster_tables'
    tables.mkdir()
    try:
        with threadpool_limits(limits=1):
            report(raw, gains, geom, tree, ll, trials, observed, stage)
        if len(PdfReader(stage/'04_clusters_K5/K5_report.pdf').pages) != 6:
            raise RuntimeError('Expected six K5 report pages')
        # Merge only K-indexed summaries; shared model readouts must be identical.
        for path in tables.glob('*.csv'):
            previous = out/'05_cluster_tables'/path.name
            if not previous.exists():
                continue
            new = pd.read_csv(path)
            old = pd.read_csv(previous)
            if 'K' in new.columns:
                if not new.K.eq(5).all() or old.K.eq(5).any():
                    raise ValueError('Unexpected K values in '+path.name)
                pd.concat([old, new], ignore_index=True).to_csv(path, index=False)
            else:
                pd.testing.assert_frame_equal(old, new)
                path.unlink()
        pd.concat([labels, ll], ignore_index=True).to_csv(stage/'selected_session_clusters.csv', index=False)
        summary = pd.read_csv(out/'02_cluster_labels/candidate_summary.csv')
        selection = pd.read_csv(out/'03_number_of_clusters/k_selection.csv')
        (stage/'02_cluster_labels').mkdir()
        pd.concat([summary, selection[selection.K.eq(5)]], ignore_index=True).sort_values('K').to_csv(
            stage/'02_cluster_labels/candidate_summary.csv', index=False)
        sizes = ll.cluster_label.value_counts().sort_index().to_dict()
        text = (out/'README.md').read_text()
        text += '\n## Five-cluster results\n\n'
        text += ('`04_clusters_K5/K5_report.pdf` contains six core pages: fingerprints, methods, signed gains, '
                 'session heatmap, choice behavior and session-mean reaction time. Individual PNGs and editable PDFs '
                 'and K5 supporting tables are included. This is the saved K5 cut of the original Ward hierarchy; '
                 'no models or hierarchy were refitted. Cluster sizes: '+str(sizes)+'. '
                 'The descriptive selected K remains 3. Existing K2–K4 reports and supplements are preserved.\n')
        (stage/'README.md').write_text(text)
        (stage/'06_audit').mkdir()
        json_write(stage/'06_audit/K5_addition_audit.json', dict(
            n_sessions=len(ll), cluster_sizes=sizes, selected_K_unchanged=completion['selected_K'],
            saved_hierarchy_labels_verified=True,
            source_sha256={str(p): data.sha(p) for p in Path(__file__).parent.glob('*.py')},
            unchanged_inputs={name: before[name] for name in [
                '01_clustering_input/ward_linkage.npy', '01_clustering_input/clustering_matrix.npy',
                '02_cluster_labels/all_candidate_labels.csv', '06_audit/reaction_time_trials.csv']}))
        # All rendering and validation finish before publishing additive results.
        for name, expected_hash in before.items():
            if data.sha(out/name) != expected_hash:
                raise RuntimeError('Output changed concurrently: '+name)
        modified = {str(p.relative_to(stage)) for p in stage.rglob('*') if p.is_file()}
        for path in stage.rglob('*'):
            if path.is_file():
                dest = out/path.relative_to(stage)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
        for name, expected_hash in before.items():
            if name not in modified and data.sha(out/name) != expected_hash:
                raise RuntimeError('Unrequested output changed: '+name)
        completion['K5_report_added'] = True
        completion['pdf_pages'] = {str(p.relative_to(out)): len(PdfReader(p).pages) for p in out.rglob('*.pdf')}
        completion['sha256'] = {str(p.relative_to(out)): data.sha(p) for p in out.rglob('*')
                                if p.is_file() and p.name != 'completion.json'}
        json_write(out/'completion.json', completion)
        print('Added', out/'04_clusters_K5/K5_report.pdf', flush=True)
    finally:
        shutil.rmtree(stage)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    add_report(parser.parse_args().output)
