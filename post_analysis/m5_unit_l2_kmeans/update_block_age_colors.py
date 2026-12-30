"""In-place update of the published unit-L2 K-means run (no refitting):

* the K3/K4/K5 block-age and sequence reports are re-rendered from their saved
  tables with the shared cluster colours (plots.COLORS);
* the K5 folder gains a single-page, enlarged copy of report page 12
  (cross-cluster sequence dynamics, all biased blocks; window centres 4-19).

Staging copy, figure validation, unchanged-table checks and completion.json
refresh as in update_k345_reports.

    OMP_NUM_THREADS=1 python -B -m post_analysis.m5_unit_l2_kmeans.update_block_age_colors
"""
import json
from pathlib import Path
import shutil
import tempfile

import matplotlib.pyplot as plt

from . import data, block_age_single_page
from .pipeline import BLOCK_AGE_K, DEFAULT_OUT, ROOT, json_write, validate_figures
from .update_k345_reports import hashes

# Same values as the published run (stated on page 1 of each report).
BLOCK_BOOTSTRAP, SCAN_BOOTSTRAP = 1000, 2000
FOLDER = '10_all_clusters_block_age_and_sequences_K{}'
SINGLE = 'K5_cross_cluster_sequences_all_biased_blocks_single_page.pdf'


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
        from .block_age_report import make_report
        for k in BLOCK_AGE_K:
            with plt.rc_context():
                make_report(stage / FOLDER.format(k), stage, BLOCK_BOOTSTRAP, SCAN_BOOTSTRAP, k)
            print(f'K{k}: block-age report re-rendered', flush=True)
        single = block_age_single_page.make(stage / FOLDER.format(5), 5)
        readme = stage / FOLDER.format(5) / 'README.md'
        readme.write_text(readme.read_text().rstrip('\n') + f'\n\n`{SINGLE}`: page 12 (cross-cluster sequence dynamics, all biased blocks) '
                          'as one enlarged page: same tables and values, no grid, window centres 4-19.\n')
        protocol = json.loads((stage / '02_cluster_labels/protocol.json').read_text())
        pdfs = validate_figures(stage, protocol)
        after = {n: d for n, d in hashes(stage).items() if n != 'completion.json'}
        changed = sorted(n for n in set(before) | set(after) if before.get(n) != after.get(n) and n != 'completion.json')
        allowed = {f'{FOLDER.format(k)}/all_clusters_block_age_and_sequence_report.pdf' for k in BLOCK_AGE_K}
        allowed |= {f'{FOLDER.format(5)}/{SINGLE}', f'{FOLDER.format(5)}/README.md', 'figure_coverage.csv'}
        unexpected = [n for n in changed if n not in allowed]
        if unexpected:
            raise RuntimeError(f'Unexpected changes (tables must be byte-identical): {unexpected}')
        if hashes(out) != before:
            raise RuntimeError('Published folder changed during the update')
        json_write(stage / '06_audit/block_age_color_update.json', dict(
            update='Block-age reports K3/K4/K5 recoloured with plots.COLORS; K5 page 12 single-page export',
            refitted=False, changed=changed, single_page=str(single.relative_to(stage)),
            source_sha256={p.name: data.sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}))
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
