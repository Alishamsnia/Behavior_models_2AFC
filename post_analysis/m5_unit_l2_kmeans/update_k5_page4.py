"""Re-render K5 page 4 (with the model-loss panel) in the published report; nothing is refitted.

    python -B -m post_analysis.m5_unit_l2_kmeans.update_k5_page4 [preview_directory]
"""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pypdf import PdfReader, PdfWriter

from . import core, data
from .illustrator_reports import save
from .pipeline import DEFAULT_OUT, json_write
from .poster_k5 import heatmap_page


def render(out, work):
    raw = pd.read_csv(out/'01_clustering_input/window_metrics_parameters.csv')
    signed = pd.read_csv(out/'01_clustering_input/signed_feature_values.csv')
    labels = pd.read_csv(out/'selected_session_clusters.csv')
    ll = labels[labels.K.eq(5)].reset_index(drop=True)
    for other in (signed, ll):
        pd.testing.assert_frame_equal(raw[data.IDS], other[data.IDS])
    gains = signed[list(core.FEATURES)].to_numpy()
    geom = core.normalize(gains)
    np.testing.assert_allclose(geom.z, np.load(out/'01_clustering_input/clustering_matrix.npy'), atol=1e-12)
    plt.rcParams.update({'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42})
    save(heatmap_page(raw, gains, geom, ll, 5), work/'K5_4_session_heatmap')
    page = work/'K5_4_session_heatmap.pdf'
    shutil.copyfile(page, work/'K5_4_session_heatmap_illustrator.pdf')
    writer = PdfWriter()
    old = PdfReader(out/'04_clusters_K5/K5_report.pdf').pages
    assert len(old) == 8
    for i, p in enumerate(old, 1):
        writer.add_page(PdfReader(page).pages[0] if i == 4 else p)
    with (work/'K5_report.pdf').open('wb') as f:
        writer.write(f)


def main():
    out = DEFAULT_OUT.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tmp)
        render(out, work)
        if len(sys.argv) > 1:
            return
        lock = out.with_name(out.name+'.lock')
        lock.mkdir()
        try:
            completion = json.loads((out/'completion.json').read_text())
            names = [f'04_clusters_K5/{p.name}' for p in sorted(work.glob('*.pdf'))]
            for n in names:
                dest = out/n
                temporary = dest.with_suffix('.tmp')
                shutil.copyfile(work/dest.name, temporary)
                os.replace(temporary, dest)
            audit = '06_audit/k5_page4_loss_panel.json'
            json_write(out/audit, dict(update='L(A), L(F), L(D), L(C), L(B) panel on K5 page 4', reclustered=False,
                       changed=names, labels_sha256=data.sha(out/'selected_session_clusters.csv'),
                       source_sha256={n: data.sha(Path(__file__).with_name(n)) for n in ('poster_k5.py', Path(__file__).name)}))
            for n in [*names, audit]:
                completion['sha256'][n] = data.sha(out/n)
            json_write(out/'completion.json', completion)
        finally:
            lock.rmdir()
    print('UPDATED', *names)


if __name__ == '__main__':
    main()
