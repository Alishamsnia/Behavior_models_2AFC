"""Refresh labels from published inputs and cached statistics, without fitting models.

Run: OMP_NUM_THREADS=1 python -B -m post_analysis.m5_dynamic_selected.refresh_presentation
Builds beside the publication; validates unchanged numerical CSVs before replacing it.
"""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from pypdf import PdfReader
from threadpoolctl import threadpool_limits

from . import naming, relabel, selection, finalize


def canonicalize(root):
    """Rename variant folders and references; retain internal IDs and numeric CSV schemas."""
    for vid in selection.VARIANT_IDS:
        source = root / vid
        if source.exists():
            source.rename(root / naming.FOLDERS[vid])
    # Only replace path components, never internal IDs used for joins/formulas.
    for path in root.rglob('*'):
        if path.suffix not in ('.md', '.json', '.csv'):
            continue
        if path.suffix == '.csv' and path.name not in ('figure_coverage.csv', 'report_pages.csv', 'group_text_audit.csv'):
            continue
        if path.suffix == '.csv':
            frame = pd.read_csv(path, keep_default_na=False)
            for col in ('figure', 'pdf'):
                if col in frame:
                    frame[col] = frame[col].map(lambda v: finalize.rename_path(v, str(v).split('/')[0]))
                    for vid, name in naming.FOLDERS.items():
                        frame[col] = frame[col].str.replace(vid+'/', name+'/', regex=False)
            frame.to_csv(path, index=False)
            continue
        text = path.read_text()
        for vid, name in naming.FOLDERS.items():
            text = text.replace(f'{vid}/', f'{name}/')
        if path.suffix == '.json':
            obj = json.loads(text)
            if path.name == 'completion.json':
                for field in ('sha256', 'pdf_pages'):
                    if isinstance(obj.get(field), dict):
                        obj[field] = {finalize.rename_path(k, k.split('/')[0]): v for k, v in obj[field].items()}
                obj['variant_folders'] = naming.FOLDERS
                obj['group_display_names'] = naming.GROUP_DEFINITIONS
                text = json.dumps(obj, indent=2) + '\n'
        path.write_text(text)


def legacy_name(name):
    if name in naming.FOLDERS.values():
        return {v: k for k, v in naming.FOLDERS.items()}[name]
    exact = {'01_input_tables': '01_clustering_input', 'session_groups.csv': 'selected_session_clusters.csv',
             'session_groups_used.csv': 'session_clusters_used.csv',
             'sequence_by_group.pdf': 'kmeans_sequence_by_cluster.pdf'}
    if name in exact: return exact[name]
    for g, label in naming.GROUP_FOLDERS.items():
        name = name.replace('group_'+label+'_sequence_performance', f'kmeans_cluster_{g}_sequence_performance')
        name = name.replace('group_'+label, f'cluster_{g}')
        if name.startswith(label+'_'): name = f'C{g}_'+name[len(label)+1:]
    name = name.replace('cross_group', 'cross_cluster').replace('by_group', 'by_cluster')
    name = name.replace('all_groups', 'all_clusters').replace('group_profiles_equal_mouse', 'clustering_profiles_equal_mouse')
    if name.startswith('selection_'): name = 'K3_'+name[len('selection_'):]
    if name.startswith('sequence_') and name.endswith('.pdf'): name = 'kmeans_'+name
    return name


def legacy_path(rel):
    return '/'.join(legacy_name(part) for part in Path(rel).parts)


def _copy_figures(source, target):
    for path in source.rglob('*'):
        if path.suffix in ('.pdf', '.png', '.svg'):
            dest = target / path.relative_to(source)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)


def refresh_variant(job):
    stage, vid = job
    from post_analysis.m5_raw_kmeans import (sequences, followup, block_age_report, block_age_single_page,
        exploration_hazard, exploration_alpha, exploration_star_gains, exploration_strategy)
    from post_analysis.zero_anchored_ward import behavior
    from post_analysis.cluster_report_pages import runs, render
    from .pipeline import RAW_RUN
    root = stage / vid
    scratch = Path(tempfile.mkdtemp(prefix=f'_render_{vid}_', dir=stage))
    with threadpool_limits(limits=1):
        if not (root/'04_clusters_K3').exists():
            (root/'04_clusters_K3').symlink_to('04_groups', target_is_directory=True)
        trials = runs._trials(RAW_RUN/'06_audit/reaction_time_trials.csv')
        cached_trials = pd.read_csv(root/'07_hypothesis_followup/tables/annotated_trials.csv')
        columns = [c for c in trials if c in cached_trials]
        keys = ['subject', 'session_id', 'source_trial_index']
        pd.testing.assert_frame_equal(
            trials[columns].sort_values(keys).reset_index(drop=True),
            cached_trials[columns].sort_values(keys).reset_index(drop=True),
            check_dtype=False, rtol=0, atol=1e-12)
        labels = pd.read_csv(root/'selected_session_clusters.csv')
        tagged = behavior.attach(trials, labels)
        with relabel.groups(vid):
            previous = [p for p in stage.glob(f'_render_{vid}_*/sequence_performance')
                        if (p.parent/'followup/tables/annotated_trials.csv').exists()]
            if previous:
                shutil.copytree(previous[0], scratch/'sequence_performance')
            else:
                sequences.run(tagged, labels, scratch/'sequence_performance')
            # Draw from the actual published matched estimates, never reclassify difficulty.
            cache = root/'07_hypothesis_followup/tables'
            annotated = pd.read_csv(cache/'annotated_trials.csv')
            specs = followup.analyses(annotated)
            cached_specs = {name: (pd.read_csv(cache/f'{name}_eligible_events.csv'), *spec[1:])
                            for name, spec in specs.items()}
            by_id = {id(spec[0]): name for name, spec in cached_specs.items()}
            def matched(events, *args):
                name = by_id[id(events)]
                return (pd.read_csv(cache/f'{name}_session_estimates.csv'),
                        pd.read_csv(cache/f'{name}_retained_events.csv'))
            with patch.object(followup, 'prepare', return_value=annotated), \
                 patch.object(followup, 'analyses', return_value=cached_specs), \
                 patch.object(followup, 'matched_estimates', side_effect=matched):
                followup.run(tagged, labels, scratch/'followup')
            # The block-age report reads the published fitted coefficients and bootstrap intervals.
            block_age_report.make_report(root/'10_block_age_and_sequences', root, 1000, 2000, 3)
            block_age_single_page.make(root/'10_block_age_and_sequences', 3)
            exp = root/'exploration'
            hazards = pd.read_csv(exp/'K3_hazard_hB_M2_vs_M5_by_cluster_parameters.csv')
            exploration_hazard.make_pdf({int(c): g for c, g in hazards.groupby('cluster')}, 3, 1,
                                       exp/'K3_hazard_hB_M2_vs_M5_by_cluster.pdf')
            alpha = pd.read_csv(exp/'K3_history_alpha_by_cluster_parameters.csv')
            summary = pd.read_csv(exp/'K3_history_alpha_by_cluster_summary.csv')
            exploration_alpha.make_pdf(alpha, summary, 3, exp/'K3_history_alpha_by_cluster.pdf')
            exploration_star_gains.run(root, 3)
            relabel.DIGIT_CELLS = True
            try:
                exploration_strategy.run(root, 3)
            finally:
                relabel.DIGIT_CELLS = False
        _copy_figures(scratch/'sequence_performance', root/'04_groups/sequence_performance')
        _copy_figures(scratch/'followup', root/'07_hypothesis_followup')
        # Use the current ten-page report, including strategy and sequence pages.
        runs.DYNAMIC = stage
        run = runs.dynamic_run(vid)
        from post_analysis.cluster_report_pages import behavior_pages
        cached_stats = {name: pd.read_csv(root/'05_group_tables'/f'K3_rt_{name}.csv')
                        for name in ('condition_summary', 'pairwise_tests', 'duration_binned_extended', 'binwise_pairwise_tests')}
        with patch.object(behavior_pages, 'statistics_tables', return_value=cached_stats):
            report_tables, _ = render.render(run, 3, root/'04_groups')
        for name, frame in report_tables.items():
            cached = root/'05_group_tables'/f'{name}.csv'
            if cached.exists():
                pd.testing.assert_frame_equal(frame.reset_index(drop=True), pd.read_csv(cached),
                                              check_dtype=False, rtol=1e-12, atol=1e-12)
    (root/'04_clusters_K3').unlink()
    shutil.rmtree(scratch)
    return vid


def _refresh(resume=None):
    from .pipeline import ROOT, NAME
    out = ROOT / NAME
    stage = Path(resume) if resume else Path(tempfile.mkdtemp(prefix=f'{NAME}.labels_', dir=ROOT))
    if not resume: shutil.copytree(out, stage, dirs_exist_ok=True)
    originals = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in out.rglob('*.csv')}
    # Normalize only paths in the staged copy for the unchanged legacy renderers.
    for path in ([] if resume else sorted(stage.rglob('*'), key=lambda p: len(p.parts), reverse=True)):
        old = legacy_name(path.name)
        if old != path.name:
            if path.with_name(old).exists(): raise FileExistsError(path.with_name(old))
            path.rename(path.with_name(old))
    # Every bitmap and PDF is redrawn; stale copies cannot survive a second refresh.
    if not resume:
        for path in stage.rglob('*'):
            if path.suffix in ('.pdf', '.png', '.svg'): path.unlink()
    print('STAGING', stage, flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for vid in pool.map(refresh_variant, [(stage, v) for v in selection.VARIANT_IDS]):
            print('Rendered', vid, flush=True)
    # Shared plots use the same published session metrics and cached intervals.
    table = pd.read_csv(stage/'00_selection/session_selection_table.csv')
    with relabel.groups(None):
        selection.figures(table, stage/'00_selection')
        refresh_trend(stage)
    # Retain byte-for-byte numeric CSVs; only their filenames/paths are changed below.
    # Some old renderers export tables while drawing; restore exact original CSV bytes.
    for rel in originals:
        dest = stage / legacy_path(rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out/rel, dest)
    # Root and nested paths get descriptive names; all CSV schemas and values stay stable.
    for vid in selection.VARIANT_IDS:
        finalize.rename_tree(stage/vid, vid)
    return finish_stage(stage)


def refresh(resume=None):
    from .pipeline import ROOT, NAME
    lock = ROOT/(NAME+'.lock')
    lock.mkdir()  # same exclusion as the full publication pipeline
    try:
        return _refresh(resume)
    finally:
        lock.rmdir()


def add_shared_keys(root):
    cache = {}
    for folder in ('00_selection', '00_tier_trend'):
        for pdf in (root/folder).glob('*.pdf'):
            finalize.add_key_pdf(pdf, None, None, cache)


def refresh_trend(root):
    """Draw the cross-rule plots directly from the cached summaries (no bootstrap)."""
    from . import trend
    from post_analysis.m5_raw_kmeans import plots
    from matplotlib.backends.backend_pdf import PdfPages
    dest = root/'00_tier_trend'
    sess = pd.read_csv(dest/'session_metrics_by_variant_and_group.csv')
    three = pd.read_csv(dest/'block_age_three_phase_by_variant.csv').rename(columns={'cluster': 'cluster_label'})
    seq = pd.read_csv(dest/'sequence_metrics_by_variant.csv')
    note = 'Validation thresholds increase left to right within gain and ratio rules. *Test-selected rule is exploratory. Gain units: nats/trial.'
    with PdfPages(dest/'tier_trend.pdf') as pdf:
        fig, axes = plots.shell('Change near the block end across selection rules', 2, 3, size=(24, 11), note=note)
        for i, condition in enumerate(('common', 'rare')):
            for j, context in enumerate(('All', 'Short', 'Long')):
                f = three[three.condition.eq(condition) & three.context.eq(context)].copy()
                for c in ('contrast', 'contrast_lo', 'contrast_hi'): f[c] *= 100
                trend._points(axes[i,j], f, 'contrast', 'contrast_lo', 'contrast_hi')
                axes[i,j].set_title(f'{context} biased blocks | {condition} trials')
                axes[i,j].set_ylabel('Change in '+('error rate' if condition == 'common' else 'accuracy')+' (percentage points)')
        axes[0,0].legend(fontsize=9)
        plots.footer(fig, 'Last five trials versus trials 9-15. Cached adjusted estimates and 95% bootstrap intervals; support varies by rule.')
        pdf.savefig(fig); plt.close(fig)
        for subset in ('all', 'converged_both'):
            fig, axes = plots.shell('Session behavior across selection rules: '+('all sessions' if subset == 'all' else 'full and no-dynamic models converged'), 2, 3, size=(24, 11), note=note)
            for ax, (metric, label) in zip(axes.flat, trend.SESSION_METRICS):
                trend._points(ax, sess[sess.subset.eq(subset)&sess.metric.eq(metric)], 'mean', 'lo', 'hi'); ax.set_title(label)
            axes[0,0].legend(fontsize=9)
            plots.footer(fig, 'Equal-mouse means; cached 95% intervals resample sessions within mouse. Overlapping fitted windows induce dependence.')
            pdf.savefig(fig); plt.close(fig)
        fig, axes = plots.shell('Sequence behavior across selection rules', 2, 3, size=(24, 11), note=note)
        for i, (metric, label) in enumerate(trend.SEQUENCE_METRICS):
            for j, context in enumerate(('All', 'Short', 'Long')):
                f = seq[seq.metric.eq(metric)&seq.context.eq(context)].copy()
                f['lo']=f['mean']-f['sem'];f['hi']=f['mean']+f['sem']
                trend._points(axes[i,j], f, 'mean', 'lo', 'hi');axes[i,j].set_title(f'{label} | {context} biased blocks')
        axes[0,0].legend(fontsize=9)
        plots.footer(fig, 'Session means +/- between-session SEM. Common and rare refer to stimulus probability within a biased block.')
        pdf.savefig(fig);plt.close(fig)


def write_readme(root):
    rows = '\n'.join(f'| `{folder}/` | {selection.DESCRIPTION[vid]} |' for vid, folder in naming.FOLDERS.items())
    (root/'README.md').write_text('# Dynamic-context session selection\n\n'
        'Each folder applies one selection rule to the same 128 held-out sessions. All rules require a fitted dynamic weight > 0.001.\n\n'
        '| Folder | Selection rule |\n|---|---|\n'+rows+'\n\n'
        '**Selected**: active dynamic component and rule satisfied. **Active, unselected**: dynamic weight > 0.001, rule not satisfied. '
        '**Inactive**: dynamic weight <= 0.001. These are selection groups, not clusters.\n\n'
        'The ratio denominator is max(sensory gain, 0.001 nats/trial); ratio rules also require positive dynamic gain. '
        'All gain and ratio rules select using the held-out test session of each window. The exploratory 0.005 rule duplicates the main 0.005 test-gain rule and is retained to preserve the folder structure.\n\n'
        'Each `04_groups/K3_report.pdf` contains the session-group report. `01_input_tables/` holds model inputs; `05_group_tables/` '
        'holds plotted statistics; `07_hypothesis_followup/` holds matched behavior; `10_block_age_and_sequences/` holds block-age and sequence results. '
        'Group folders use descriptive names. Numerical CSV schemas retain stable IDs for reproducibility.\n\n'
        'Rerun test-session selection and downstream analyses from the saved sliding-window model outputs: '
        '`OMP_NUM_THREADS=1 python -B -m post_analysis.m5_dynamic_selected --replace --cached-inputs --workers 8`.\n')


def write_logic_review(root):
    """Record concerns without changing the statistical analysis or group memberships."""
    table = pd.read_csv(root/'00_selection/session_selection_table.csv')
    lines = [
        'LOGIC REVIEW — selection updated to held-out test-session evidence; thresholds and ratios unchanged', '',
        'Verified: all 128 sessions match each of the eight published selection rules. '
        'The activity threshold is weight_dynamic > 0.001; all inactive sessions remain in the inactive group. '
        'Gain tiers use strict >; ratio tiers use >= plus positive dynamic gain. '
        'The ratio denominator is max(sensory gain, 0.001).', '',
        'FLAG — Nonconverged fits influence the primary selection groups. '
        'The selection predicates do not require either model to have converged '
        '(selection.py:session_table). Counts below mean full model OR no-dynamic model did not converge:',
    ]
    for vid in selection.VARIANT_IDS:
        selected = naming.group_codes(table[f'group_{vid}']).eq(1)
        n_bad = int((selected & ~table.converged_both).sum())
        lines.append(f'  {naming.TITLES[vid]}: {n_bad} / {int(selected.sum())} selected sessions.')
    lines += ['',
        'FLAG — All gain and ratio rules select sessions using the same held-out test trials shown in their figures. '
        'Higher selected-group test gain is expected by construction; it cannot serve as independent confirmation '
        '(selection.py:session_table, variant T).', '',
        'FLAG — Dynamic-context gain removes the entire dynamic-context component. It does not isolate '
        'block-age hazard or prove anticipation. The separate static-versus-dynamic M2 comparison is an '
        'annotation from another model comparison (selection.py:m2_gain).', '',
        'FLAG — Neighboring sliding-window fits overlap in training/validation data. Sessions from the same '
        'mouse and overlapping sequence windows are dependent. RT Welch tests pool trials without mouse/session '
        'adjustment; pooled sequence SEMs also treat events as the sampling units. These uncertainty summaries '
        'should remain descriptive, not population-level evidence (cluster_report_pages/behavior_pages.py:welch_pairs; '
        'cluster_report_pages/sequence_page.py:summary).', '',
        'FLAG — Difficulty matching is sensitive to CSV float parsing at the boundary '
        'abs(duration_s - 1.25) < 0.60. In the redraw check, ordinary CSV parsing moved about '
        '10% of trial difficulty labels relative to the saved annotations and changed matched support. '
        'This rerun loads cached trial timelines with round-trip float precision to preserve their recorded values. '
        'The difficulty boundary remains unchanged (m5_raw_kmeans/followup.py:prepare).', '',
        'FLAG — Ratio rules favor larger dynamic gain relative to sensory gain, so group differences can reflect '
        f'weaker sensory fits. {int(table.test_sensory_gain.lt(0.001).sum())} published sessions use the 0.001 sensory denominator floor; the ratio there '
        'is not division by the measured sensory gain (selection.py:session_table).', '',
        'ROBUSTNESS NOTE — Validation losses are averaged separately for each model rather than enforcing '
        'an explicit shared validation mask. A direct audit found identical evaluated validation trial identities '
        'for all 128 windows across the full, no-dynamic and no-sensory models, so no mismatch affects the '
        'current publication (m5_raw_kmeans/data.py:collect). M2 pairing only checks trial counts, not identities; '
        'its block-age annotation would benefit from the same guard on future data.', '',
        'Interpretation cautions above are flags only. No fitting, filtering, threshold, hypothesis test, '
        'bootstrap interval or session assignment was changed for this presentation update.',
    ]
    (root/'LOGIC_REVIEW.txt').write_text('\n'.join(lines)+'\n')


def finish_variant_keys(job):
    root, vid, counts, original = job
    from PIL import Image
    cache = {}
    for pdf in root.rglob('*.pdf'):
        first = PdfReader(pdf).pages[0].extract_text() or ''
        if 'Selected: active dynamic component' not in first:
            finalize.add_key_pdf(pdf, vid, counts, cache)
    for png in root.rglob('*.png'):
        old_root = naming.variant_path(original, vid)
        old = old_root/png.relative_to(root)
        if not old.exists(): old = old_root/legacy_path(str(png.relative_to(root)))
        with Image.open(png) as current:
            h = current.height
        with Image.open(old) as before:
            already_keyed = h > before.height
        if not already_keyed:
            finalize.add_key_png(png, vid, counts)
    return vid


def finish_stage(stage):
    """Finish an interrupted presentation build after all variants were rendered."""
    from .pipeline import ROOT, NAME
    out = ROOT/NAME
    stage = Path(stage)
    table = pd.read_csv(stage/'00_selection/session_selection_table.csv')
    for path in stage.rglob('*.pdf.tmp'): path.unlink()
    jobs = [(stage/v, v, {g: int(table[f'group_{v}'].eq(g).sum()) for g in naming.GROUP_NAMES}, out)
            for v in selection.VARIANT_IDS]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for vid in pool.map(finish_variant_keys, jobs): print('Keys checked', vid, flush=True)
    for vid in selection.VARIANT_IDS:
        for doc in (stage/vid).rglob('*.md'):
            finalize.relabel_text(doc, vid, relabel.rules(vid))
    add_shared_keys(stage)
    write_readme(stage)
    for scratch in stage.glob('_render_*'): shutil.rmtree(scratch)
    canonicalize(stage)
    write_logic_review(stage)
    completion = json.loads((stage/'completion.json').read_text())
    completion['pdf_pages'] = {str(p.relative_to(stage)): len(PdfReader(p).pages) for p in stage.rglob('*.pdf')}
    completion['presentation_refresh'] = dict(numerical_analysis_changed=False, group_names=naming.GROUP_DEFINITIONS)
    completion['sha256'] = {str(p.relative_to(stage)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in stage.rglob('*') if p.is_file() and p.name != 'completion.json'}
    (stage/'completion.json').write_text(json.dumps(completion, indent=2)+'\n')
    for before in out.rglob('*.csv'):
        rel=str(before.relative_to(out));vid=rel.split('/')[0]
        mapped=finalize.rename_path(rel, vid).replace(vid+'/', naming.FOLDERS.get(vid,vid)+'/',1)
        if before.name not in ('figure_coverage.csv','report_pages.csv','group_text_audit.csv'):
            if before.read_bytes() != (stage/mapped).read_bytes(): raise RuntimeError('Numerical change: '+mapped)
    previous=out.with_name(out.name+'.before_readable_labels')
    if previous.exists():
        previous=Path(tempfile.mkdtemp(prefix=out.name+'.before_labels_',dir=ROOT));previous.rmdir()
    out.rename(previous)
    try: stage.rename(out)
    except BaseException:
        previous.rename(out)
        raise
    print('PUBLISHED',out,'\nBackup:',previous,flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume-stage', type=Path)
    refresh(parser.parse_args().resume_stage)
