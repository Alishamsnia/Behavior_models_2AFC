"""Audited staged publication for the independent Ward analysis."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import expit
from matplotlib.backends.backend_pdf import PdfPages
from pypdf import PdfReader
from threadpoolctl import threadpool_limits

from post_analysis.zero_anchored_ward import behavior
from . import core, data, plots, followup, sequences, sensitivity

NAME='sliding_window_pattern_exploration_zero_anchored_colstd_rowl2_ward_four_features_m5'
ROOT=data.BASE/'pooled/clustering'
DEFAULT_OUT=ROOT/NAME
REFERENCE=ROOT/'sliding_window_pattern_exploration_rbf_four_features_star'
FOLDERS=['01_clustering_input','02_cluster_labels','03_number_of_clusters','05_cluster_tables','06_audit',
         '07_comparison_to_frozen','07_hypothesis_followup','08_scaling_sensitivity']


def json_write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,default=lambda v: v.item() if isinstance(v,np.generic) else str(v),allow_nan=False)+'\n')


def file_hashes(folder):
    return {str(p.resolve()):data.sha(p) for p in sorted(folder.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}


def readouts(raw,labels,tables):
    rows=[]
    for model in core.MODELS:
        for r in raw.to_dict('records'):
            def value(name):
                return r.get(f'param__{model}__{name}', np.nan)
            result={key:r[key] for key in data.IDS};result['model']=model
            result['test_nll_on_common_trials']=r['nll__'+model]
            result['test_nll_minus_full_m5']=r['nll__'+model]-r['nll__'+core.FULL]
            if np.isfinite(value('w')):
                result.update(noise_sd_08=np.sqrt(value('w')*.8**2+value('s0')**2),
                              noise_sd_17=np.sqrt(value('w')*1.7**2+value('s0')**2),decision_bias_kappa=value('kappa'))
            for history in ('action', 'wsls'):
                alpha = value(f'alpha_{history}')
                if np.isfinite(alpha) and alpha > 0:
                    result[f'{history}_alpha'] = alpha
                    result[f'{history}_mean_update_lag'] = 1/alpha
                    for lag in (1,3,8):
                        result[f'{history}_weight_at_lag_{lag}'] = alpha*(1-alpha)**(lag-1)
            if np.isfinite(value('ah')):
                for age in (10,23,35):
                    result[f'hazard_{age}'] = expit(value('ah')+value('bh')*(age-23))
            if np.isfinite(value('delta0')):
                result['subjective_block_contrast'] = expit(value('delta0'))-.5
            rows.append(result)
    f=pd.DataFrame(rows);f.to_csv(tables/'functional_model_readouts.csv',index=False)
    tagged=labels.merge(f,on=data.IDS,validate='many_to_many')
    cols=[c for c in f if c not in data.IDS+['model']]
    tagged.groupby(['K','cluster_label','subject','model'])[cols].median().to_csv(tables/'selected_functional_parameter_profiles.csv')
    parameters=[]
    for k,ll in labels.groupby('K'):
        group=raw.merge(ll[core.KEYS+['cluster_label']],on=core.KEYS,validate='one_to_one')
        for c,g in group[group.cluster_label.gt(0)].groupby('cluster_label'):
            for column in raw.filter(regex='^(param__|nll__)'):
                values=g[column]
                parameters.append(dict(K=k,cluster_label=c,feature=column,median=values.median(),q25=values.quantile(.25),q75=values.quantile(.75)))
    pd.DataFrame(parameters).to_csv(tables/'model_parameter_profiles.csv',index=False)


def rt_transitions(trans,out,tables,pdf):
    fig,axes=plots.shell('K=3: reaction time aligned to block transitions',3,4,size=(22,15),
                         note='Same adjusted events as the choice page; rows split by current outcome. Pooled event mean +/- SEM; y scales vary.')
    records=[]
    for row,outcome in enumerate(['All outcomes','Reward','Punish']):
        for col,(kind,cat) in enumerate([('S2L',0),('S2L',1),('L2S',0),('L2S',1)]):
            e=trans[trans.kind.eq(kind)&trans.category_long.eq(cat)]
            if outcome!='All outcomes':e=e[e.outcome.eq(outcome)]
            records.extend(plots.plot_event(axes[row,col],e,3,f'{kind} / category {cat} / {outcome}',value='latency_s'))
    plots.footer(fig,'Warm-up, pre-choice negative lick times and invalid scalar RT excluded without removing timeline positions.\nOpen -1 marker copies previous eligible matching-category trial; overlapping events and pooled SEM are descriptive.')
    plots.save(fig,out/'K3_8_reaction_time_transitions',pdf)
    trans.to_csv(tables/'K3_rt_transition_events.csv',index=False)
    pd.concat(records,ignore_index=True).to_csv(tables/'K3_rt_transition_summary.csv',index=False)


def report(raw,gains,geom,tree,labels,trials,observed,out):
    tables=out/'05_cluster_tables';pages=[];profiles=[];raw_profiles=[];beh_profiles=[];orders=[];bins=[];choices=[];contrasts=[];support=[]
    readouts(raw,labels,tables)
    for k,ll in labels.groupby('K',sort=True):
        k=int(k);ll=ll.reset_index(drop=True);dest=out/f'04_clusters_K{k}';dest.mkdir()
        tagged=behavior.attach(trials,ll)
        signed=pd.DataFrame(gains,columns=core.FEATURES).assign(subject=raw.subject,cluster_label=ll.cluster_label)
        signed=signed[signed.cluster_label.gt(0)]
        raw_profiles.append(plots.means_equal_mouse(signed,list(core.FEATURES)).reset_index().assign(K=k))
        trans,rare=behavior.event_tables(tagged)
        trans.to_csv(tables/f'K{k}_choice_transition_events.csv',index=False);rare.to_csv(tables/f'K{k}_choice_rare_events.csv',index=False)
        with PdfPages(dest/f'K{k}_report.pdf') as pdf:
            fig,pr,bpr=plots.fingerprint(raw,gains,geom,ll,observed,k);profiles.append(pr);beh_profiles.append(bpr)
            plots.save(fig,dest/f'K{k}_1_fingerprint',pdf)
            plots.save(plots.methods(k),dest/f'K{k}_2_methods',pdf)
            plots.save(plots.gain_details(raw,gains,ll,k),dest/f'K{k}_3_gains_raw_units',pdf)
            fig,order=plots.session_heatmap(raw,gains,geom,ll,tree,k);orders.append(order)
            plots.save(fig,dest/f'K{k}_4_session_heatmap',pdf)
            # Separate explicitly named editable PDF for reference navigation.
            shutil.copyfile(dest/f'K{k}_4_session_heatmap.pdf',dest/f'K{k}_4_session_heatmap_illustrator.pdf')
            titles=['fingerprint','methods','gains_raw_units','session_heatmap']
            if k in (4, 5):
                from . import k4_figures, k5_figures
                renderer = k4_figures if k == 4 else k5_figures
                titles+=renderer.render(tagged,trans,rare,dest,tables,pdf)
                choices.append(pd.read_csv(tables/f'K{k}_choice_behavior_plotted.csv'))
                for condition,mask in behavior.rt_masks(tagged).items():
                    for c in range(1,k+1):
                        frame=tagged[mask & tagged.cluster_label.eq(c) & tagged.latency_eligible]
                        b=behavior.binned(frame,'latency_s',session_weighted=True)
                        if not b.empty:bins.append(b.assign(K=k,cluster_label=c,condition=condition))
            else:
                fig,cstats=plots.choice_page(tagged,k,trans,rare);choices.append(cstats.assign(K=k));plots.save(fig,dest/f'K{k}_5_choice_behavior',pdf)
                fig,b=plots.reaction_page(tagged,k);bins.append(b);plots.save(fig,dest/f'K{k}_6_reaction_time',pdf)
                titles+=['choice_behavior','reaction_time']
            if k==3:
                plots.rt_extension(tagged,k,dest,tables,pdf)
                rt_transitions(trans,dest,tables,pdf)
                titles+=['reaction_time_mean_sem','reaction_time_shared_bins','reaction_time_transitions']
            for i,title in enumerate(titles,1):pages.append(dict(K=k,page=i,analysis=title,pdf=f'04_clusters_K{k}/K{k}_report.pdf'))
        # Cross-cluster effects per mouse, never pooling absent mice into zeros.
        ob=observed.merge(ll[core.KEYS+['cluster_label']],on=core.KEYS,validate='one_to_one')
        cols=observed.select_dtypes('number').columns.tolist()
        mouse=ob[ob.cluster_label.gt(0)].groupby(['subject','cluster_label'])[cols].mean()
        for c,group in ob[ob.cluster_label.gt(0)].groupby('cluster_label'):
            for metric in cols:
                available=group.dropna(subset=[metric])
                support.append(dict(K=k,cluster_label=c,metric=metric,n_sessions=len(available),n_mice=available.subject.nunique(),
                                    mice='/'.join(sorted(available.subject.unique()))))
        for metric in cols:
            wide=mouse[metric].unstack('cluster_label').reindex(columns=range(1,k+1))
            for a in range(1,k):
                for b in range(a+1,k+1):
                    for subject,row in wide.iterrows():
                        contrasts.append(dict(K=k,subject=subject,metric=metric,cluster_a=a,cluster_b=b,difference=row[a]-row[b]))
        print(f'Rendered Ward K={k}: '+str(ll.cluster_label.value_counts().sort_index().to_dict()),flush=True)
    for name,frame in [('report_pages',pd.DataFrame(pages)),('normalized_profiles_equal_mouse',pd.concat(profiles)),
                       ('gain_profiles_equal_mouse',pd.concat(raw_profiles)),('behavior_profile_support',pd.DataFrame(support)),
                       ('behavior_profiles_equal_mouse',pd.concat(beh_profiles)),('session_heatmap_order',pd.concat(orders)),
                       ('reaction_time_binned',pd.concat(bins)),('choice_behavior_binned',pd.concat(choices)),
                       ('behavior_contrasts_by_mouse',pd.DataFrame(contrasts))]:
        frame.to_csv(tables/f'{name}.csv',index=False)
    return pd.DataFrame(pages)


def analysis(out, results, raw_root, replicates):
    for folder in FOLDERS:(out/folder).mkdir(parents=True)
    raw,gains,trials,pred_audit,paired_audit,paired,sources=data.collect(results)
    trials,rt_audit,raw_sources=data.raw_behavior(trials,raw_root);sources.update(raw_sources)
    geom,tree,candidates,selection,draws,loo,optimal=core.clustering(gains,raw.subject.to_numpy(),replicates=replicates)
    required = {2, 3, 4, 5}
    if not required.issubset(candidates):
        raise ValueError('The reference report requires distinct K2, K3, K4 and K5 partitions')
    ks = sorted(required | {optimal})
    input_dir=out/'01_clustering_input';audit_dir=out/'06_audit';tables=out/'05_cluster_tables';k_dir=out/'03_number_of_clusters'
    for name,values in [('signed_feature_values',gains),('positive_feature_values',geom.positive),
                        ('column_scaled_feature_values',geom.scaled),('normalized_feature_values',geom.z)]:
        pd.concat([raw[data.IDS],pd.DataFrame(values,columns=core.FEATURES)],axis=1).to_csv(input_dir/f'{name}.csv',index=False)
    raw.to_csv(input_dir/'window_metrics_parameters.csv',index=False)
    trials.to_csv(audit_dir/'reaction_time_trials.csv',index=False)
    pred_audit.to_csv(audit_dir/'prediction_input_audit.csv',index=False)
    paired_audit.to_csv(audit_dir/'paired_test_trial_audit.csv',index=False)
    paired.to_csv(audit_dir/'paired_test_trial_losses.csv',index=False)
    rt_audit.to_csv(tables/'reaction_time_input_audit.csv',index=False)
    np.save(input_dir/'clustering_matrix.npy',geom.z);np.save(input_dir/'euclidean_distances.npy',core.distance_matrix(geom.z[geom.eligible]))
    np.save(input_dir/'ward_linkage.npy',tree)
    pd.DataFrame(dict(feature=core.FEATURES,global_sample_sd=geom.positive.std(axis=0,ddof=1),denominator=geom.scale,
                      negative_clamped_count=np.sum(gains<0,axis=0))).to_csv(input_dir/'feature_scaling.csv',index=False)
    row_audit=raw[data.IDS].assign(pre_l2_norm=geom.norm,final_l2_norm=np.linalg.norm(geom.z,axis=1),
                                 eligible=geom.eligible,positive_coordinate_count=np.sum(geom.positive>0,axis=1))
    row_audit.to_csv(input_dir/'session_normalization_audit.csv',index=False)
    pd.DataFrame(dict(feature=core.FEATURES,label=core.LABELS,formula=core.FORMULAS,
                      reduced_model=core.REDUCED,full_model=core.FULL,
                      raw_units='nats/trial',clustering_units='dimensionless',selected=True)).to_csv(input_dir/'feature_manifest.csv',index=False)
    pd.DataFrame(gains,columns=core.FEATURES).corr().to_csv(input_dir/'raw_feature_correlations.csv')
    labels=pd.concat([raw[data.IDS].assign(variant=NAME,K=k,cluster_label=candidates[k]) for k in ks],ignore_index=True)
    all_labels=pd.concat([raw[data.IDS].assign(K=k,cluster_label=lab) for k,lab in candidates.items()],ignore_index=True)
    labels.to_csv(out/'selected_session_clusters.csv',index=False)
    all_labels.to_csv(out/'02_cluster_labels/all_candidate_labels.csv',index=False)
    selection.to_csv(k_dir/'k_selection.csv',index=False);selection[selection.K.isin(ks)].to_csv(out/'02_cluster_labels/candidate_summary.csv',index=False)
    draws.to_csv(k_dir/'subsample_stability.csv',index=False);loo.to_csv(k_dir/'leave_one_mouse_out.csv',index=False)
    print(f'Descriptive selected K={optimal}; silhouette={selection.loc[selection.K.eq(optimal),"silhouette"].iloc[0]:.4f}',flush=True)
    plots.save(plots.k_figure(selection,tree,raw,geom,candidates,optimal),k_dir/'k_selection')
    plots.save(plots.normalization_figure(raw,gains,geom),input_dir/'normalization_audit')
    # Full labeled dendrogram and mouse-removal audit are separate from the compact K page.
    fig,axes=plots.shell('Ward hierarchy: all held-out sessions',1,1,size=(22,8),note='Ward merge distances; labels show mouse and chronological held-out rank.')
    from scipy.cluster.hierarchy import dendrogram
    dendrogram(tree,ax=axes[0,0],labels=[f'{r.subject}:{r.test_rank}' for r in raw[geom.eligible].itertuples()],leaf_rotation=90,leaf_font_size=6)
    axes[0,0].set_ylabel('Ward merge distance');plots.save(fig,k_dir/'ward_dendrogram')
    fig,axes=plots.shell('Sensitivity to omitting each mouse',1,1,size=(11,6),note='Scaling and Ward refitted on remaining mice; ARI compares assignments on retained sessions.')
    for subject,g in loo.groupby('omitted_mouse'):axes[0,0].plot(g.K,g.ari,'o-',label=subject)
    axes[0,0].set_ylabel('ARI');axes[0,0].set_xlabel('K');axes[0,0].legend();plots.save(fig,k_dir/'leave_one_mouse_out')
    observed=behavior.interpretation_metrics(trials);observed.to_csv(tables/'observed_session_metrics.csv',index=False)
    report(raw,gains,geom,tree,labels,trials,observed,out)
    for k in ks:
        ll = labels[labels.K.eq(k)].reset_index(drop=True)
        sequences.run(behavior.attach(trials, ll), ll, out/f'04_clusters_K{k}/sequence_performance')
    ll3=labels[labels.K.eq(3)].reset_index(drop=True);tagged=behavior.attach(trials,ll3)
    followup.run(tagged,ll3,out/'07_hypothesis_followup')
    rt_audit.to_csv(out/'07_hypothesis_followup/tables/raw_session_audit.csv',index=False)
    sensitivity.run(raw,gains,labels,out/'08_scaling_sensitivity')
    old_labels=REFERENCE/'selected_session_clusters.csv'
    if old_labels.exists():
        sources[str(old_labels.resolve())]=data.sha(old_labels)
        sensitivity.historical(labels,old_labels,out/'07_comparison_to_frozen')
    else:raise FileNotFoundError('Reference label CSV required for requested comparison figures: '+str(old_labels))
    protocol=dict(name=NAME,features=list(core.FEATURES),formulas=list(core.FORMULAS),
                  n_sessions=len(raw),n_trials=len(trials),n_common_evaluated_test_trials=int(paired.common_evaluated.sum()),
                  normalization=dict(clamp='max(0, signed gain)',column_scale='Global sample SD of positive gains, ddof=1; no centering',
                                     row_scale='u / sqrt(sum(u**2) + epsilon**2)',epsilon=core.EPSILON,
                                     zero_columns='Denominator 1 for all-zero coordinate; reject nonzero constant coordinate',
                                     zero_rows='Excluded from Ward; retained as unresolved label 0',
                                     weak_rows='Norms exported; no arbitrary reliability cutoff or claim of gain uncertainty'),
                  clustering=dict(method='Ward',metric='Euclidean',input='Normalized coordinates directly',label_numbering='Descending size; first session breaks ties'),
                  k_selection=dict(candidate_K=selection.K.tolist(),selected_K=optimal,reported_K=ks,
                                   rule='Maximum Euclidean silhouette, smaller K on ties; descriptive only; no all-mice constraint',
                                   stability_replicates=replicates,subsample_fraction=.8,seed=core.SEED,refit_scaling=True),
                  cohort=dict(data.COUNTS), full_model=core.FULL, reduced_models=dict(zip(core.FEATURES, core.REDUCED)),
                  scores='Mean paired test-choice NLL of the reduced model minus model A on the common five-model evaluated mask',
                  behavioral_scoring='Full model evaluation mask for descriptive choice summaries, full timeline retained',
                  annotations='All parameters and observed behavior are descriptive, never used in distances or K selection',
                  caveats=['Gains are predictive contrasts, not additive strategy fractions','Clamping pools negative and zero estimates',
                           'Row normalization discards magnitude, including meaningful magnitude differences',
                           'Overlapping training windows/sessions and behavioral events are dependent','No trial bootstrap uncertainty was estimated'],
                  versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__))
    json_write(out/'02_cluster_labels/protocol.json',protocol)
    return protocol, sources

STYLE_REFERENCE = ROOT / 'sliding_window_pattern_exploration_zero_anchored_colstd_rowl2_ward_four_features_star'


def validate_figures(output, protocol):
    """Check all requested reference figures and the actual PDF page counts."""
    rows = []
    for path in sorted(STYLE_REFERENCE.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in {'.pdf', '.png', '.svg'}:
            continue
        relative = path.relative_to(STYLE_REFERENCE)
        if relative.parts[0] == '09_cluster3_block_age_analysis':
            continue
        if not (output / relative).is_file():
            raise RuntimeError(f'Missing reference figure: {relative}')
        rows.append(dict(reference_family=str(relative.parent), new_figure=str(relative),
                         adaptation='Reference layout rendered with M5 test sessions and cluster labels'))
    if not rows:
        raise RuntimeError('The existing reference figure directory is required for layout validation')
    pd.DataFrame(rows).to_csv(output / 'figure_coverage.csv', index=False)

    pdfs = {str(path.relative_to(output)): len(PdfReader(path).pages)
            for path in sorted(output.rglob('*.pdf'))}
    expected = {
        '07_hypothesis_followup/hypothesis_followup_all_clusters.pdf': 8,
        '10_all_clusters_block_age_and_sequences/all_clusters_block_age_and_sequence_report.pdf': 15,
    }
    for k in protocol['k_selection']['reported_K']:
        folder = f'04_clusters_K{k}'
        expected[f'{folder}/K{k}_report.pdf'] = {3: 9, 4: 8, 5: 8}.get(k, 6)
        seq = f'{folder}/sequence_performance'
        expected[f'{seq}/ward_sequence_overview.pdf'] = k
        expected[f'{seq}/ward_sequence_context_overview.pdf'] = 3
        expected[f'{seq}/ward_sequence_by_cluster.pdf'] = 3 * k
        for cluster in range(1, k+1):
            expected[f'{seq}/ward_cluster_{cluster}_sequence_performance.pdf'] = 3
        if k in (4, 5):
            expected[f'{folder}/K{k}_updated_pages_5_to_8.pdf'] = 4
    for name, count in expected.items():
        if pdfs.get(name) != count:
            raise RuntimeError(f'{name}: expected {count} pages, found {pdfs.get(name)}')
    fixed_layout = [f'04_clusters_K{k}/K{k}_report.pdf' for k in (2, 3, 4, 5)]
    fixed_layout.append('10_all_clusters_block_age_and_sequences/all_clusters_block_age_and_sequence_report.pdf')
    for name in fixed_layout:
        original = PdfReader(STYLE_REFERENCE / name)
        updated = PdfReader(output / name)
        dimensions = lambda pdf: [(float(p.mediabox.width), float(p.mediabox.height)) for p in pdf.pages]
        np.testing.assert_allclose(dimensions(updated), dimensions(original), atol=.01, rtol=0,
                                   err_msg=f'Reference page dimensions or order changed: {name}')
    return pdfs


def write_readme(output, protocol):
    selection = protocol['k_selection']
    (output / 'README.md').write_text(f"""# M5 zero-anchored Ward session clustering

Run from the repository root with `python -B -m post_analysis.m5_ward`.

There are {protocol['n_sessions']} held-out sessions across MC06, MC07, MC08 and YH24LG.
Each session has four equally paired contrast estimates in nats per test trial.
For full model A and reduced models B/C/D/F, sensory = L(F) - L(A),
action = L(D) - L(A), WSLS = L(C) - L(A), and dynamic = L(B) - L(A).
Each difference is averaged over trials evaluated by all five models. Positive
gain favors A. Reduced models were fitted separately, so these are predictive
ablation gains and need not add to a total.

The clustering geometry matches the reference. Take the positive part of each
session gain, divide by the pooled sample SD for that feature without centering,
and normalize the session vector by its L2 norm (epsilon 1e-12). Use Euclidean
Ward directly. Sessions with all four positive parts zero retain unresolved
label 0. Signed results and norms before row normalization are exported.
The clustering is descriptive and does not measure trial-level gain uncertainty.

- `01_clustering_input`: signed, positive, scaled and normalized features, distances and hierarchy.
- `02_cluster_labels`, `03_number_of_clusters`: candidate K=2–8 labels, stability and mouse-removal checks.
- `04_clusters_K*/`: K2–K5 reports plus the silhouette-selected K if different.
  Selected K={selection['selected_K']}. Each report has its E/F sequence supplement.
  K4/K5 include eight-page Illustrator reports with live text and vector heatmaps.
- `05_cluster_tables`: observed behavior, fitted M5 annotations, events, RT bins and cluster summaries.
- `06_audit`: shared-mask trial losses, per-model score and count checks, verified raw behavior and source hashes.
- `07_comparison_to_frozen`: comparison with the reference RBF labels using shared resolved test sessions.
- `07_hypothesis_followup`: descriptive follow-ups for the new K3 partition.
- `08_scaling_sensitivity`: alternative Ward geometries.
- `10_all_clusters_block_age_and_sequences`: the 15-page all-cluster report based on M5 K5 labels.
  Block phase comparisons require complete biased blocks long enough for nonoverlapping windows.
- `figure_coverage.csv` and `completion.json`: checks of reference figure paths and PDF page counts.

Post-clustering behavioral and RT summaries describe the same sessions that
defined the clusters. Trial-pooled SEM and Welch comparisons follow the
reference figure convention and are exploratory.
""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path, default=data.REPO / 'results_sliding_window')
    parser.add_argument('--raw-root', type=Path, default=data.RAW_ROOT)
    parser.add_argument('--stability-replicates', type=int, default=100)
    parser.add_argument('--block-bootstrap', type=int, default=1000)
    parser.add_argument('--scan-bootstrap', type=int, default=2000)
    args = parser.parse_args()
    if min(args.stability_replicates, args.block_bootstrap, args.scan_bootstrap) < 1:
        parser.error('Replicate counts must be positive')
    out = DEFAULT_OUT
    if out.exists() or out.is_symlink():
        parser.error(f'Output already exists: {out}. Archive it before running again.')

    # Only this new analysis can write into the staging tree.
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = out.with_name(out.name + '.lock')
    try:
        lock.mkdir()
    except FileExistsError:
        parser.error(f'Another M5 report may be running: {lock}')
    try:
        stage = Path(tempfile.mkdtemp(prefix=out.name + '.staging_', dir=out.parent))
        print('STAGING', stage, flush=True)
        source_code = {}
        for folder in (Path(__file__).parent, data.REPO / 'post_analysis/zero_anchored_ward',
                       data.REPO / 'post_analysis/cluster3_block_age',
                       data.REPO / 'post_analysis/cluster_block_age_k5'):
            source_code.update(file_hashes(folder))
        with threadpool_limits(limits=1):
            protocol, sources = analysis(stage, args.results_root, args.raw_root, args.stability_replicates)
            write_readme(stage, protocol)
            from .illustrator_reports import refresh
            refresh(stage)
            from . import block_age
            trials = pd.read_csv(stage / '06_audit/reaction_time_trials.csv', float_precision='round_trip')
            labels = pd.read_csv(stage / 'selected_session_clusters.csv')
            block_age.run(trials, labels[labels.K.eq(5)], stage, args.block_bootstrap, args.scan_bootstrap)

        pdfs = validate_figures(stage, protocol)
        sources.update(source_code)
        changed = [path for path, digest in sources.items() if data.sha(path) != digest]
        if changed:
            raise RuntimeError(f'Input files changed during analysis: {changed[:5]}')
        json_write(stage / '06_audit/source_manifest.json',
                   [dict(path=path, sha256=digest) for path, digest in sorted(sources.items())])
        json_write(stage / '06_audit/preservation_audit.json',
                   dict(input_files_rechecked=True, count=len(sources)))
        hashes = {str(path.relative_to(stage)): data.sha(path) for path in sorted(stage.rglob('*'))
                  if path.is_file() and path != stage / 'completion.json'}
        json_write(stage / 'completion.json', dict(complete=True, n_sessions=protocol['n_sessions'],
                   selected_K=protocol['k_selection']['selected_K'], pdf_pages=pdfs, sha256=hashes))
        if out.exists() or out.is_symlink():
            raise FileExistsError(f'Output appeared during the run: {out}')
        stage.rename(out)
        print('PUBLISHED', out, flush=True)
    except BaseException:
        if 'stage' in locals():
            print('Incomplete staging retained for diagnosis:', stage, flush=True)
        raise
    finally:
        lock.rmdir()
