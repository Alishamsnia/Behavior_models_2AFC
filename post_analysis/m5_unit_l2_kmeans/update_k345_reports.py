"""In-place update of the published unit-L2 K-means run (no reclustering):

* K3 report rebuilt in the K5 layout (8 pages, identical page sizes);
* page 5 of the K3/K4/K5 reports gains a 'Neutral block' psychometric panel
  with all clusters superimposed.

Works on a full staging copy of the published folder, re-renders with the
package's own code, re-runs the pipeline's figure validation, refreshes
completion.json, then swaps the staging copy in. Labels, inputs and every
file outside the K3/K4/K5 report folders and their tables are checked to be
unchanged.

    OMP_NUM_THREADS=1 python -B -m post_analysis.m5_unit_l2_kmeans.update_k345_reports
"""
import json
from pathlib import Path
import shutil
import tempfile

import pandas as pd
from threadpoolctl import threadpool_limits

from post_analysis.zero_anchored_ward import behavior
from . import data, k3_figures
from .illustrator_reports import refresh
from .pipeline import DEFAULT_OUT, ROOT, RENDERER_K, json_write, validate_figures

K5_TITLES = ['fingerprint', 'methods', 'gains_raw_units', 'session_heatmap', 'choice_behavior',
             'reaction_time_shared_bins_with_statistics', 'reaction_time_mean_sem_with_statistics',
             'reaction_time_transitions']
STALE_K3 = ['04_clusters_K3/K3_7_reaction_time_shared_bins.pdf']
# Files allowed to change; everything else must be byte-identical afterwards.
ALLOWED_PREFIXES = ('04_clusters_K3/', '04_clusters_K4/', '04_clusters_K5/')
ALLOWED_FILES = {'README.md', 'completion.json', 'figure_coverage.csv',
                 '06_audit/illustrator_export_audit.json', '06_audit/k345_layout_update.json',
                 '05_cluster_tables/report_pages.csv', '05_cluster_tables/reaction_time_binned.csv',
                 '05_cluster_tables/choice_behavior_binned.csv',
                 *(f'05_cluster_tables/K{k}_choice_behavior_plotted.csv' for k in RENDERER_K),
                 *(f'05_cluster_tables/K3_rt_{n}.csv' for n in ('condition_summary', 'pairwise_tests',
                   'duration_binned_extended', 'binwise_pairwise_tests', 'transition_events', 'transition_summary')),
                 '05_cluster_tables/K3_rt_extension_methods.json'}


def hashes(folder):
    return {str(p.relative_to(folder)): data.sha(p) for p in sorted(folder.rglob('*')) if p.is_file()}


def load(stage):
    labels = pd.read_csv(stage / 'selected_session_clusters.csv')
    trials = pd.read_csv(stage / '06_audit/reaction_time_trials.csv')
    for col in ['model_evaluated', 'negative_lick', 'latency_eligible', 'choice_eligible', 'is_rare']:
        trials[col] = data.binary_flags(trials[col])
    return labels, trials


def update(stage):
    tables = stage / '05_cluster_tables'
    labels, trials = load(stage)
    # 1. K3 statistics tables in the K5 schema (same values; verified separately).
    scratch = Path(tempfile.mkdtemp(prefix='k3_render_', dir=stage.parent))
    try:
        tagged3 = behavior.attach(trials, labels[labels.K.eq(3)].reset_index(drop=True))
        trans3, rare3 = behavior.event_tables(tagged3)
        k3_figures.render(tagged3, trans3, rare3, scratch, tables, None)
    finally:
        shutil.rmtree(scratch)
    for name in STALE_K3:
        (stage / name).unlink()
    # 2. Pages and report PDFs for K3/K4/K5 (writes K{k}_choice_behavior_plotted.csv).
    refresh(stage)
    # 3. Aggregate tables: same constructions as pipeline.report for K in RENDERER_K.
    pages = pd.read_csv(tables / 'report_pages.csv')
    pages = pages[~pages.K.isin(RENDERER_K)]
    pages = pd.concat([pages] + [pd.DataFrame(dict(K=k, page=range(1, 9), analysis=K5_TITLES,
                                                   pdf=f'04_clusters_K{k}/K{k}_report.pdf')) for k in RENDERER_K])
    pages.sort_values(['K', 'page']).to_csv(tables / 'report_pages.csv', index=False)
    bins = pd.read_csv(tables / 'reaction_time_binned.csv')
    tagged3 = behavior.attach(trials, labels[labels.K.eq(3)].reset_index(drop=True))
    new_bins = []
    for condition, mask in behavior.rt_masks(tagged3).items():
        for c in range(1, 4):
            frame = tagged3[mask & tagged3.cluster_label.eq(c) & tagged3.latency_eligible]
            b = behavior.binned(frame, 'latency_s', session_weighted=True)
            if not b.empty:
                new_bins.append(b.assign(K=3, cluster_label=c, condition=condition))
    bins = pd.concat([bins[bins.K.ne(3)], pd.concat(new_bins)], ignore_index=True)
    bins.sort_values('K', kind='stable').to_csv(tables / 'reaction_time_binned.csv', index=False)
    choices = pd.read_csv(tables / 'choice_behavior_binned.csv')
    choices = pd.concat([choices[~choices.K.isin(RENDERER_K)]] +
                        [pd.read_csv(tables / f'K{k}_choice_behavior_plotted.csv') for k in RENDERER_K], ignore_index=True)
    choices.to_csv(tables / 'choice_behavior_binned.csv', index=False)


def main():
    out = DEFAULT_OUT.resolve()
    lock = out.with_name(out.name + '.lock')
    lock.mkdir()
    try:
        before = hashes(out)
        stage = Path(tempfile.mkdtemp(prefix=out.name + '.update_', dir=ROOT))
        shutil.rmtree(stage)
        shutil.copytree(out, stage)
        print('STAGING', stage, flush=True)
        with threadpool_limits(limits=1):
            update(stage)
        protocol = json.loads((stage / '02_cluster_labels/protocol.json').read_text())
        pdfs = validate_figures(stage, protocol)
        after = {name: digest for name, digest in hashes(stage).items() if name != 'completion.json'}
        changed = sorted(n for n in set(before) | set(after) if before.get(n) != after.get(n))
        unexpected = [n for n in changed if not n.startswith(ALLOWED_PREFIXES) and n not in ALLOWED_FILES]
        if unexpected:
            raise RuntimeError(f'Unexpected changes outside the K3/K4/K5 reports: {unexpected}')
        if hashes(out) != before:
            raise RuntimeError('Published folder changed during the update')
        audit = dict(update='K3 in K5 layout; neutral-block psychometric panel on page 5 of K3/K4/K5',
                     reclustered=False, labels_sha256=data.sha(stage / 'selected_session_clusters.csv'),
                     removed=[n for n in changed if n not in after and n != 'completion.json'], changed=changed,
                     source_sha256={p.name: data.sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))})
        json_write(stage / '06_audit/k345_layout_update.json', audit)
        completion = json.loads((out / 'completion.json').read_text())
        completion['pdf_pages'] = pdfs
        completion['sha256'] = {n: d for n, d in hashes(stage).items() if n != 'completion.json'}
        json_write(stage / 'completion.json', completion)
        retired = out.with_name(out.name + '.replaced')
        out.rename(retired)
        stage.rename(out)
        shutil.rmtree(retired, ignore_errors=True)
        if retired.exists():
            print('NOTE: files still open elsewhere (e.g. a PDF viewer) remain in', retired, flush=True)
        print('UPDATED', out, f'({len(changed)} files changed)', flush=True)
    finally:
        lock.rmdir()


if __name__ == '__main__':
    main()
