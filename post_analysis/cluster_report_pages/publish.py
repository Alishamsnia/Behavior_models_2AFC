"""Build every K-report into a review folder, then (separately) publish that exact build.

    python -B -m post_analysis.cluster_report_pages.publish build   [--jobs 8]
    python -B -m post_analysis.cluster_report_pages.publish publish

build:   renders all runs x K into tmp/report_layout_preview/all/<run>/K<k>/ (pages + tables). Read-only on results.
publish: for each built report: removes the top-level K<k>_* page files of the published report folder
         (sequence_performance/ and other subfolders are kept), copies the built pages in, writes the report tables,
         refreshes report_pages.csv, and updates sha256 / pdf_pages in the run's completion.json. An audit JSON
         lists every file written or removed.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil

import pandas as pd
from pypdf import PdfReader

from . import render, runs, model_nll

BUILD = model_nll.REPO/'tmp/report_layout_preview/all'
AUDIT_NAME = 'report_layout_update_20261130.json'
DATE = '2026-11-30'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jobs():
    for key, make in runs.all_runs():
        ks = (3,) if key.startswith('dynamic_') else (2, 3, 4, 5)
        for k in ks:
            yield key, k


def build_one(key, k):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        run = dict(runs.all_runs())[key]()
        dest = BUILD/key/f'K{k}'
        if dest.exists():
            shutil.rmtree(dest)
        tables, methods = render.render(run, k, dest/'pages')
        render.write_tables(tables, methods, k, dest/'tables')
        targets = dict(report_dirs=[str(p) for p in run.report_dirs(k)], tables_dir=str(run.tables_dir))
        (dest/'targets.json').write_text(json.dumps(targets, indent=2))
        pages = len(PdfReader(dest/'pages'/f'K{k}_report.pdf').pages)
        if pages != len(render.PAGE_NAMES):
            raise RuntimeError(f'{key} K{k}: {pages} pages')
    return key, k


def build(n_jobs):
    BUILD.mkdir(parents=True, exist_ok=True)
    todo = list(jobs())
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        futures = {pool.submit(build_one, key, k): (key, k) for key, k in todo}
        for future in as_completed(futures):
            key, k = future.result()
            print('built', key, f'K{k}', flush=True)
    print(f'BUILD COMPLETE: {len(todo)} reports in {BUILD}')


def completion_root(path):
    """Nearest ancestor folder holding a completion.json with a sha256 or pdf_pages map."""
    for parent in Path(path).parents:
        if (parent/'completion.json').is_file():
            return parent
        if parent == runs.CLUSTERING:
            break
    return None


def publish():
    changes = {}   # completion root -> {'written': {rel: path}, 'removed': [rel]}
    log = []

    def note(path, removed=False):
        root = completion_root(path)
        if root is None:
            return
        entry = changes.setdefault(root, dict(written={}, removed=[]))
        rel = str(Path(path).relative_to(root))
        if removed:
            entry['removed'].append(rel)
        else:
            entry['written'][rel] = Path(path)
    for key, k in jobs():
        source = BUILD/key/f'K{k}'
        current = dict(runs.all_runs())[key]()
        targets = dict(report_dirs=[str(p) for p in current.report_dirs(k)], tables_dir=str(current.tables_dir))
        built = sorted((source/'pages').iterdir())
        from post_analysis.m5_dynamic_selected.finalize import rename_path
        def output_name(name):
            return rename_path(name, key.removeprefix('dynamic_')) if key.startswith('dynamic_') else name
        if len(PdfReader(source/'pages'/f'K{k}_report.pdf').pages) != len(render.PAGE_NAMES):
            raise RuntimeError(f'{key} K{k}: built report has the wrong page count')
        for folder in map(Path, targets['report_dirs']):
            folder.mkdir(parents=True, exist_ok=True)
            for old in sorted(folder.iterdir()):
                if old.is_file() and (old.name.startswith(f'K{k}_') or (key.startswith('dynamic_') and old.name.startswith('selection_')) or old.name == 'ILLUSTRATOR_README.md'):
                    if not any(output_name(b.name) == old.name for b in built):
                        note(old, removed=True)
                        log.append(dict(action='removed', path=str(old)))
                    old.unlink()
            for new in built:
                shutil.copyfile(new, folder/output_name(new.name))
                note(folder/output_name(new.name))
                log.append(dict(action='written', path=str(folder/output_name(new.name))))
        tables = Path(targets['tables_dir'])
        tables.mkdir(parents=True, exist_ok=True)
        for new in sorted((source/'tables').iterdir()):
            shutil.copyfile(new, tables/output_name(new.name))
            note(tables/output_name(new.name))
            log.append(dict(action='written', path=str(tables/output_name(new.name))))
        pages_csv = tables/'report_pages.csv'
        if pages_csv.is_file():
            frame = pd.read_csv(pages_csv)
            pdf = frame.loc[frame.K.eq(k), 'pdf'].iloc[0] if frame.K.eq(k).any() else f'04_clusters_K{k}/K{k}_report.pdf'
            if key.startswith('dynamic_'): pdf = '04_groups/K3_report.pdf'
            frame = pd.concat([frame[frame.K.ne(k)], pd.DataFrame(dict(K=k, page=range(1, len(render.PAGE_TITLES)+1), analysis=render.PAGE_TITLES, pdf=pdf))])
            frame.sort_values(['K', 'page']).to_csv(pages_csv, index=False)
            note(pages_csv)
        print('published', key, f'K{k}', flush=True)
    for root, entry in changes.items():
        path = root/'completion.json'
        completion = json.loads(path.read_text())
        for rel in entry['removed']:
            for field in ('sha256', 'pdf_pages'):
                if isinstance(completion.get(field), dict):
                    completion[field].pop(rel, None)
        for rel, file in entry['written'].items():
            if isinstance(completion.get('sha256'), dict):
                completion['sha256'][rel] = sha(file)
            if isinstance(completion.get('pdf_pages'), dict) and file.suffix == '.pdf':
                completion['pdf_pages'][rel] = len(PdfReader(file).pages)
        completion['report_layout_update'] = dict(date=DATE, audit=AUDIT_NAME,
                                                  layout='10 pages for every K; shared builder post_analysis/cluster_report_pages')
        path.write_text(json.dumps(completion, indent=2, sort_keys=True)+'\n')
        audit = dict(date=DATE, reclustered=False, refitted=False,
                     changes='10-page K-reports for K2-K5 (K3 only for selection variants); page 3 cluster profiles; '
                             'page 4 model-loss heatmaps with Figure-25 names; page 6 square panels; clusters numbered by '
                             'descending median sensory value, the page-3 bar (display order for the Ward gain-over-sensory run); '
                             'page 2 methods in math notation with every symbol defined; page 9 strategy over time '
                             '(held-out chronology, sliding window 20%/step 10%); page 10 sequence dynamics on all biased '
                             'blocks (centres 4-19, new C-C-R row; C-C-C and C-C-R-C events verified against the published '
                             'files); dark cluster separators; no grids.',
                     written=sorted(entry['written']), removed=sorted(entry['removed']),
                     source_sha256={p.name: sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))})
        (root/AUDIT_NAME).write_text(json.dumps(audit, indent=2)+'\n')
    (BUILD/'publish_log.json').write_text(json.dumps(log, indent=2))
    print(f'PUBLISHED: {len(log)} file writes/removals; completion.json updated in {len(changes)} folders')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=['build', 'publish'])
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    build(args.jobs) if args.step == 'build' else publish()
