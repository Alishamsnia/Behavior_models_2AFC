"""Add missing sequence-performance supplements for all published Ward K values."""
import json
from pathlib import Path
import tempfile
import shutil

import pandas as pd
from pypdf import PdfReader
from threadpoolctl import threadpool_limits

from . import data, behavior, sequences
from .pipeline import DEFAULT_OUT, json_write


def main(out=DEFAULT_OUT):
    out=Path(out).resolve()
    completion=json.loads((out/'completion.json').read_text())
    before={str(p.relative_to(out)):data.sha(p) for p in out.rglob('*') if p.is_file()}
    for name,value in completion['sha256'].items():
        if before.get(name)!=value:raise ValueError('Published output changed: '+name)
    labels=pd.read_csv(out/'selected_session_clusters.csv')
    trials=pd.read_csv(out/'06_audit/reaction_time_trials.csv')
    for col in ['model_evaluated','negative_lick','latency_eligible','choice_eligible','is_rare']:
        trials[col]=data.binary_flags(trials[col])
    ks=sorted(labels.K.unique())
    stage=Path(tempfile.mkdtemp(prefix='ward_sequences_',dir=out.parent))
    added=[]
    try:
        with threadpool_limits(limits=1):
            for k in ks:
                relative=Path(f'04_clusters_K{k}/sequence_performance')
                if (out/relative).exists():
                    used=pd.read_csv(out/relative/'session_clusters_used.csv')
                    expected=labels[labels.K.eq(k)].reset_index(drop=True)
                    pd.testing.assert_frame_equal(used[expected.columns],expected)
                    print(f'K{k}: existing sequence report verified',flush=True)
                    continue
                ll=labels[labels.K.eq(k)].reset_index(drop=True)
                print(f'K{k}: rendering sequence performance',flush=True)
                sequences.run(behavior.attach(trials,ll),ll,stage/relative)
                assert len(PdfReader(stage/relative/'ward_sequence_overview.pdf').pages)==k
                assert len(PdfReader(stage/relative/'ward_sequence_context_overview.pdf').pages)==3
                assert len(PdfReader(stage/relative/'ward_sequence_by_cluster.pdf').pages)==3*k
                summary=pd.read_csv(stage/relative/'window_summary.csv')
                assert set(summary.cluster_label)==set(range(1,k+1))
                assert summary['mean'].between(0,1).all()
                added.append(int(k));print(f'K{k}: validated all {k} clusters',flush=True)
        for name,value in before.items():
            if data.sha(out/name)!=value:raise RuntimeError('Concurrent output change: '+name)
        for k in added:
            relative=Path(f'04_clusters_K{k}/sequence_performance')
            shutil.copytree(stage/relative,out/relative)
        for name,value in before.items():assert data.sha(out/name)==value,name
        json_write(out/'06_audit/sequence_report_additions.json',dict(added_K=added,existing_K_verified=[int(k) for k in ks if k not in added],
                    all_existing_outputs_unchanged=True,source_sha256={str(p):data.sha(p) for p in [Path(__file__),Path(sequences.__file__)]}))
        readme=out/'README.md'
        readme.write_text(readme.read_text()+'\n## Sequence-performance supplements for every reported K\n\nK2, K3, K4 and K5 each have a sequence_performance folder: pooled E/F overviews, block-context overviews, per-cluster and per-mouse details, event identities, window summaries and methods. Existing K3 results are retained. New figures include PDF, PNG and editable-text SVG exports.\n')
        completion['sha256']={str(p.relative_to(out)):data.sha(p) for p in out.rglob('*') if p.is_file() and p.name!='completion.json'}
        completion['pdf_pages']={str(p.relative_to(out)):len(PdfReader(p).pages) for p in out.rglob('*.pdf')}
        json_write(out/'completion.json',completion)
        print('COMPLETE: sequence performance available for',ks,flush=True)
    finally:shutil.rmtree(stage)


if __name__=='__main__':main()
