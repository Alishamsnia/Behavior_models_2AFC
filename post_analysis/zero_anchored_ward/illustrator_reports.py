"""Export K4/K5 reports with poster layouts and Illustrator-editable vectors.

Run: python -m post_analysis.zero_anchored_ward.illustrator_reports
"""
import json
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pypdf import PdfReader, PdfWriter
from threadpoolctl import threadpool_limits

from . import core, data, plots, behavior, k4_figures, k5_figures
from .poster_k5 import gains_page, heatmap_page
from .pipeline import DEFAULT_OUT, json_write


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
    fig.savefig(target.with_suffix('.svg'),facecolor='white')
    fig.savefig(target.with_suffix('.png'),dpi=220,facecolor='white')
    root=ET.parse(target.with_suffix('.svg')).getroot()
    assert not root.findall('.//{http://www.w3.org/2000/svg}image'), 'Embedded raster in '+str(target)
    assert root.findall('.//{http://www.w3.org/2000/svg}text'), 'Text was outlined in '+str(target)
    plt.close(fig)


def refresh(out=DEFAULT_OUT):
    out=Path(out).resolve()
    completion=json.loads((out/'completion.json').read_text())
    before={str(p.relative_to(out)):data.sha(p) for p in out.rglob('*') if p.is_file()}
    for name,value in completion['sha256'].items():
        if before.get(name)!=value:raise ValueError('Published file changed: '+name)
    raw=pd.read_csv(out/'01_clustering_input/window_metrics_parameters.csv')
    signed=pd.read_csv(out/'01_clustering_input/signed_feature_values.csv')
    pd.testing.assert_frame_equal(raw[data.IDS], signed[data.IDS])
    gains=signed[list(core.FEATURES)].to_numpy();geom=core.normalize(gains)
    np.testing.assert_allclose(geom.z,np.load(out/'01_clustering_input/clustering_matrix.npy'),atol=1e-12)
    tree=np.load(out/'01_clustering_input/ward_linkage.npy')
    labels=pd.read_csv(out/'selected_session_clusters.csv')
    observed=pd.read_csv(out/'05_cluster_tables/observed_session_metrics.csv')
    trials=pd.read_csv(out/'06_audit/reaction_time_trials.csv')
    for col in ['model_evaluated','negative_lick','latency_eligible','choice_eligible','is_rare']:
        trials[col]=data.binary_flags(trials[col])
    stage=Path(tempfile.mkdtemp(prefix='illustrator_reports_',dir=out.parent))
    plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42})
    try:
        with threadpool_limits(limits=1):
            for k,module in [(4,k4_figures),(5,k5_figures)]:
                dest=stage/f'04_clusters_K{k}';dest.mkdir()
                ll=labels[labels.K.eq(k)].reset_index(drop=True)
                pd.testing.assert_frame_equal(raw[data.IDS],ll[data.IDS])
                expected=np.zeros(len(raw),dtype=int);expected[geom.eligible]=core.partition(tree,k)
                np.testing.assert_array_equal(ll.cluster_label,expected)
                tagged=behavior.attach(trials,ll);trans,rare=behavior.event_tables(tagged)
                tables=out/'05_cluster_tables'
                summary=pd.read_csv(tables/f'K{k}_rt_condition_summary.csv')
                tests=pd.read_csv(tables/f'K{k}_rt_pairwise_tests.csv')
                duration=pd.read_csv(tables/f'K{k}_rt_duration_binned_extended.csv')
                bin_tests=pd.read_csv(tables/f'K{k}_rt_binwise_pairwise_tests.csv')
                figures=[('1_fingerprint',lambda:plots.fingerprint(raw,gains,geom,ll,observed,k)[0]),
                         ('2_methods',lambda:plots.methods(k)),
                         ('3_gains_raw_units',lambda:gains_page(raw,gains,ll,k)),
                         ('4_session_heatmap',lambda:heatmap_page(raw,gains,geom,ll,tree,k)),
                         ('5_choice_behavior',lambda:module.choice_page(tagged,trans,rare)[0]),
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
                with (dest/f'K{k}_updated_pages_5_to_8.pdf').open('wb') as f:last.write(f)
                fig=module.mean_page(summary,tests,error='sd');fig.set_size_inches(26,26)
                save(fig,dest/f'K{k}_7_reaction_time_mean_sd')
                shutil.copy2(dest/f'K{k}_4_session_heatmap.pdf',dest/f'K{k}_4_session_heatmap_illustrator.pdf')
                (dest/'ILLUSTRATOR_README.md').write_text(
                    f'# K{k} Illustrator figures\n\nOpen individual SVGs in Illustrator for editable text, vector heatmap cells, lines and points. '
                    'Individual PDFs contain embedded TrueType fonts and vector artwork. All eight pages and the SD supplement have SVG/PDF/220-dpi PNG versions. '
                    'Install DejaVu Sans if Illustrator requests a font substitution. No .ai file is required: open an SVG or PDF and use Save As to create one.\n\n'
                    'Pages 3, 6 and 7 are square. Page 4 uses aligned heatmaps, cluster counts and categorical mouse colors. '
                    'Scientific values, partition labels and statistical methods are unchanged. SVGs have been checked for live text and absence of embedded images.\n')
        # Render and validate before replacing published figure files.
        for name,value in before.items():
            if data.sha(out/name)!=value:raise RuntimeError('Concurrent output change: '+name)
        for path in stage.rglob('*'):
            if path.is_file():shutil.copy2(path,out/path.relative_to(stage))
        for name,value in before.items():
            if not name.startswith(('04_clusters_K4/','04_clusters_K5/')):
                assert data.sha(out/name)==value, name
        readme=out/'README.md'
        readme.write_text(readme.read_text()+'\n## Illustrator-ready K4 and K5 reports\n\nBoth reports now use square pages 3, 6 and 7 and the poster-style page 4. Every report figure and the SD supplement has an editable SVG/PDF plus a 220-dpi PNG. Heatmap cells are vectors, not embedded images; SVG labels remain live text. See ILLUSTRATOR_README.md in each report folder. Numerical tables, labels, inputs and K2/K3 outputs are unchanged.\n')
        json_write(out/'06_audit/illustrator_export_audit.json',dict(K=[4,5],live_svg_text=True,no_embedded_svg_images=True,
                   square_pages=[3,6,7],data_and_tables_unchanged=True,
                   source_sha256={str(p):data.sha(p) for p in [Path(__file__),Path(__file__).with_name('poster_k5.py')]}))
        completion['sha256']={str(p.relative_to(out)):data.sha(p) for p in out.rglob('*') if p.is_file() and p.name!='completion.json'}
        completion['pdf_pages']={str(p.relative_to(out)):len(PdfReader(p).pages) for p in out.rglob('*.pdf')}
        json_write(out/'completion.json',completion)
        print('Completed K4/K5 Illustrator exports',flush=True)
    finally:shutil.rmtree(stage)


if __name__=='__main__':refresh()
