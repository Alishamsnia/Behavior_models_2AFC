"""Export K3/K4/K5 reports with the K5 poster layout as vector PDFs (no PNG/SVG by request)."""
from pathlib import Path
import shutil
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pypdf import PdfReader, PdfWriter
from threadpoolctl import threadpool_limits

from . import core, data, plots, k3_figures, k4_figures, k5_figures
from post_analysis.zero_anchored_ward import behavior
from .poster_k5 import gains_page, heatmap_page
from .pipeline import json_write


def vectorize(fig):
    """Replace imshow tiles by vector meshes without changing cell coordinates."""
    for ax in fig.axes:
        limits = ax.get_xlim(), ax.get_ylim()
        for im in list(ax.images):
            values = im.get_array()
            left, right, bottom, top = im.get_extent()
            rows, cols = values.shape
            yy = np.linspace(top, bottom, rows+1) if im.origin == 'upper' else np.linspace(bottom, top, rows+1)
            ax.pcolormesh(np.linspace(left,right,cols+1), yy, values,
                          cmap=im.get_cmap(), norm=im.norm, shading='flat',
                          linewidth=0, antialiased=False, rasterized=False, zorder=im.get_zorder())
            im.remove()
        for collection in ax.collections:
            collection.set_rasterized(False)
        ax.set_xlim(limits[0]);ax.set_ylim(limits[1])
    return fig


def save(fig, target):
    vectorize(fig)
    fig.savefig(target.with_suffix('.pdf'),facecolor='white')
    plt.close(fig)


def refresh(out):
    out=Path(out).resolve()

    before={str(p.relative_to(out)):data.sha(p) for p in out.rglob('*') if p.is_file()}
    raw=pd.read_csv(out/'01_clustering_input/window_metrics_parameters.csv')
    signed=pd.read_csv(out/'01_clustering_input/signed_feature_values.csv')
    pd.testing.assert_frame_equal(raw[data.IDS], signed[data.IDS])
    gains=signed[list(core.FEATURES)].to_numpy();geom=core.normalize(gains)
    np.testing.assert_allclose(geom.z,np.load(out/'01_clustering_input/clustering_matrix.npy'),atol=1e-12)
    labels=pd.read_csv(out/'selected_session_clusters.csv')
    observed=pd.read_csv(out/'05_cluster_tables/observed_session_metrics.csv')
    trials=pd.read_csv(out/'06_audit/reaction_time_trials.csv')
    for col in ['model_evaluated','negative_lick','latency_eligible','choice_eligible','is_rare']:
        trials[col]=data.binary_flags(trials[col])
    stage=Path(tempfile.mkdtemp(prefix='illustrator_reports_',dir=out.parent))
    plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42})
    try:
        with threadpool_limits(limits=1):
            for k,module in [(3,k3_figures),(4,k4_figures),(5,k5_figures)]:
              with plots.singleton_note(labels[labels.K.eq(k)]):
                    dest=stage/f'04_clusters_K{k}';dest.mkdir()
                    ll=labels[labels.K.eq(k)].reset_index(drop=True)
                    pd.testing.assert_frame_equal(raw[data.IDS],ll[data.IDS])
                    expected=core.full_labels(geom,k)
                    np.testing.assert_array_equal(ll.cluster_label,expected)
                    tagged=behavior.attach(trials,ll);trans,rare=behavior.event_tables(tagged)
                    tables=out/'05_cluster_tables'
                    summary=pd.read_csv(tables/f'K{k}_rt_condition_summary.csv')
                    tests=pd.read_csv(tables/f'K{k}_rt_pairwise_tests.csv')
                    duration=pd.read_csv(tables/f'K{k}_rt_duration_binned_extended.csv')
                    bin_tests=pd.read_csv(tables/f'K{k}_rt_binwise_pairwise_tests.csv')
                    choice_records=[]
    
                    def choice():
                        fig,records=module.choice_page(tagged,trans,rare)
                        choice_records.append(records)
                        return fig
    
                    figures=[('1_fingerprint',lambda:plots.fingerprint(raw,gains,geom,ll,observed,k)[0]),
                             ('2_methods',lambda:plots.methods(k)),
                             ('3_gains_raw_units',lambda:gains_page(raw,gains,ll,k)),
                             ('4_session_heatmap',lambda:heatmap_page(raw,gains,geom,ll,k)),
                             ('5_choice_behavior',choice),
                             ('6_reaction_time',lambda:module.duration_page(duration,bin_tests)),
                             ('7_reaction_time_mean_sem',lambda:module.mean_page(summary,tests)),
                             ('8_reaction_time_transitions',lambda:module.transition_page(trans)[0])]
                    writer=PdfWriter();last=PdfWriter()
                    for i,(name,make) in enumerate(figures,1):
                        fig=make()
                        if i in [6,7]:fig.set_size_inches(26,26)
                        save(fig,dest/f'K{k}_{name}')
                        page=PdfReader(dest/f'K{k}_{name}.pdf').pages[0]
                        if i in [3,6,7]:assert abs(float(page.mediabox.width)-float(page.mediabox.height))<.01
                        writer.add_page(page)
                        if i>=5:last.add_page(page)
                        print(f'K{k}: exported page {i}',flush=True)
                    with (dest/f'K{k}_report.pdf').open('wb') as f:writer.write(f)
                    (stage/'05_cluster_tables').mkdir(exist_ok=True)
                    choice_records[0].to_csv(stage/'05_cluster_tables'/f'K{k}_choice_behavior_plotted.csv',index=False)
                    with (dest/f'K{k}_updated_pages_5_to_8.pdf').open('wb') as f:last.write(f)
                    fig=module.mean_page(summary,tests,error='sd');fig.set_size_inches(26,26)
                    save(fig,dest/f'K{k}_7_reaction_time_mean_sd')
                    shutil.copy2(dest/f'K{k}_4_session_heatmap.pdf',dest/f'K{k}_4_session_heatmap_illustrator.pdf')
                    (dest/'ILLUSTRATOR_README.md').write_text(
                        f'# K{k} Illustrator figures\n\nIndividual PDFs contain embedded TrueType fonts (editable text) and vector artwork, including vector heatmap cells. '
                        'Only PDFs are produced for this variant (no PNG/SVG). Open a PDF in Illustrator and use Save As to create an .ai file. '
                        'Install DejaVu Sans if Illustrator requests a font substitution.\n\n'
                        'Pages 3, 6 and 7 are square. Page 4 uses aligned heatmaps, cluster counts and categorical mouse colors. '
                        'Scientific values, partition labels and statistical methods are unchanged. \n')
        # Render and validate before replacing published figure files.
        for name,value in before.items():
            if data.sha(out/name)!=value:raise RuntimeError('Concurrent output change: '+name)
        for path in stage.rglob('*'):
            if path.is_file():shutil.copy2(path,out/path.relative_to(stage))
        for name,value in before.items():
            plotted={f'05_cluster_tables/K{k}_choice_behavior_plotted.csv' for k in (3,4,5)}
            if not name.startswith(('04_clusters_K3/','04_clusters_K4/','04_clusters_K5/')) and name not in plotted:
                assert data.sha(out/name)==value, name
        readme=out/'README.md'
        section='\n## Illustrator-ready K3, K4 and K5 reports\n\nAll three reports use the K5 layout: square pages 3, 6 and 7, the poster-style page 4, and page 5 psychometrics for all / neutral / short / long blocks with all clusters superimposed, exported as vector PDFs with embedded fonts. See ILLUSTRATOR_README.md in each report folder. Labels and inputs are unchanged.\n'
        text=readme.read_text().split('\n## Illustrator-ready K4 and K5 reports')[0].split('\n## Illustrator-ready K3, K4 and K5 reports')[0]
        readme.write_text(text.rstrip('\n')+'\n'+section)
        json_write(out/'06_audit/illustrator_export_audit.json',dict(K=[3,4,5],formats=['pdf'],
                   square_pages=[3,6,7],data_and_tables_unchanged=True,
                   source_sha256={str(p):data.sha(p) for p in [Path(__file__),Path(__file__).with_name('poster_k5.py')]}))
        print('Completed K3/K4/K5 Illustrator exports',flush=True)
    finally:shutil.rmtree(stage)


