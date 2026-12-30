"""Audited staged publication for the M5 unnormalized K-means (unique contribution) analysis."""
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

NAME='sliding_window_pattern_exploration_zero_anchored_raw_kmeans_four_features_m5'
ROOT=data.BASE/'pooled/clustering'
DEFAULT_OUT=ROOT/NAME
L2=ROOT/'sliding_window_pattern_exploration_zero_anchored_rowl2_kmeans_four_features_m5'
LINF=ROOT/'sliding_window_pattern_exploration_zero_anchored_rowlinf_kmeans_four_features_m5'
WARD=ROOT/'Version2_ward is the best'/'sliding_window_pattern_exploration_zero_anchored_colstd_rowl2_ward_four_features_m5'
FOLDERS=['01_clustering_input','02_cluster_labels','03_number_of_clusters','05_cluster_tables','06_audit',
         '07_comparison_to_ward_m5','07_comparison_to_l2_kmeans_m5','07_comparison_to_linf_kmeans_m5','07_hypothesis_followup','08_scaling_sensitivity','09_strategy_angle']
BLOCK_AGE_K=(3,4,5)
# K3, K4 and K5 share the K5 report layout (8 pages, same page sizes, poster pages 3-4).
RENDERER_K=(3,4,5)


def renderer_for(k):
    from . import k3_figures, k4_figures, k5_figures
    return {3: k3_figures, 4: k4_figures, 5: k5_figures}[k]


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


def report(raw,gains,geom,labels,trials,observed,out):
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
        with plots.singleton_note(ll), PdfPages(dest/f'K{k}_report.pdf') as pdf:
            fig,pr,bpr=plots.fingerprint(raw,gains,geom,ll,observed,k);profiles.append(pr);beh_profiles.append(bpr)
            plots.save(fig,dest/f'K{k}_1_fingerprint',pdf)
            plots.save(plots.methods(k),dest/f'K{k}_2_methods',pdf)
            plots.save(plots.gain_details(raw,gains,ll,k),dest/f'K{k}_3_gains_raw_units',pdf)
            fig,order=plots.session_heatmap(raw,gains,geom,ll,k);orders.append(order)
            plots.save(fig,dest/f'K{k}_4_session_heatmap',pdf)
            # Separate explicitly named editable PDF for reference navigation.
            shutil.copyfile(dest/f'K{k}_4_session_heatmap.pdf',dest/f'K{k}_4_session_heatmap_illustrator.pdf')
            titles=['fingerprint','methods','gains_raw_units','session_heatmap']
            if k in RENDERER_K:
                renderer = renderer_for(k)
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
        print(f'Rendered K-means K={k}: '+str(ll.cluster_label.value_counts().sort_index().to_dict()),flush=True)
    for name,frame in [('report_pages',pd.DataFrame(pages)),('clustering_profiles_equal_mouse',pd.concat(profiles)),
                       ('gain_profiles_equal_mouse',pd.concat(raw_profiles)),('behavior_profile_support',pd.DataFrame(support)),
                       ('behavior_profiles_equal_mouse',pd.concat(beh_profiles)),('session_heatmap_order',pd.concat(orders)),
                       ('reaction_time_binned',pd.concat(bins)),('choice_behavior_binned',pd.concat(choices)),
                       ('behavior_contrasts_by_mouse',pd.DataFrame(contrasts))]:
        frame.to_csv(tables/f'{name}.csv',index=False)
    return pd.DataFrame(pages)


def strategy_angle(raw,geom,labels,out):
    """Continuous sensory-to-action index theta; descriptive, same sessions as the clusters."""
    import matplotlib.pyplot as plt
    folder=out/'09_strategy_angle'
    table=raw[data.IDS].assign(sensory_positive=geom.positive[:,0],action_positive=geom.positive[:,1],
                               theta_rad=geom.theta,theta_deg=np.degrees(geom.theta),angle_valid=np.isfinite(geom.theta),
                               off_plane_share=geom.off_plane_share,largest_positive_gain=geom.norm,eligible=geom.eligible)
    for k in core.REPORT_K:
        table[f'cluster_K{k}']=labels[labels.K.eq(k)].cluster_label.to_numpy()
    table.to_csv(folder/'strategy_angle_by_session.csv',index=False)
    summary=[]
    for k in core.REPORT_K:
        for c,g in table[table[f'cluster_K{k}'].gt(0)].groupby(f'cluster_K{k}'):
            summary.append(dict(K=k,cluster_label=c,n_sessions=len(g),n_mice=g.subject.nunique(),
                                theta_deg_median=g.theta_deg.median(),theta_deg_min=g.theta_deg.min(),theta_deg_max=g.theta_deg.max(),
                                off_plane_share_median=g.off_plane_share.median(),off_plane_share_max=g.off_plane_share.max()))
    pd.DataFrame(summary).to_csv(folder/'theta_by_cluster.csv',index=False)
    mice=list(plots.MOUSE_MARKERS);ticks=[0,np.pi/8,np.pi/4,3*np.pi/8,np.pi/2];tick_labels=['0\nsensory','22.5','45','67.5','90\naction']
    with PdfPages(folder/'theta_over_sessions.pdf') as pdf:
        for k in core.REPORT_K:
            fig,axes=plots.shell(f'K={k}: sensory-to-action angle theta across held-out sessions',2,2,size=(17,11),
                                 note='theta = atan2(g+ action, g+ sensory). 0 = pure sensory, 90 deg = pure action history. Points colored by K-means cluster (C1 = highest mean sensory gain).')
            for ax,mouse in zip(axes.flat,mice):
                g=table[table.subject.eq(mouse)].sort_values('window_id')
                ax.plot(g.window_id,g.theta_rad,color='.75',lw=1,zorder=1)
                for c in range(1,k+1):
                    h=g[g[f'cluster_K{k}'].eq(c)]
                    ax.scatter(h.window_id,h.theta_rad,color=plots.COLORS[c-1],s=36,zorder=2,label=f'C{c}',
                               edgecolors=np.where(h.off_plane_share.gt(.1),'black','none'))
                ax.set_yticks(ticks,['0','22.5','45','67.5','90']);ax.set_ylim(-.05,np.pi/2+.05)
                ax.set_title(mouse);ax.set_xlabel('window_id (held-out session order)');ax.set_ylabel('theta (deg)')
                ax.legend(fontsize=8,frameon=False,ncol=k)
            plots.footer(fig,'Black outline: more than 10% of the gain vector\'s squared length is WSLS + dynamic, where theta (a 2-D index) is a weaker summary.\nDescriptive: theta is computed from the same gains that define the clusters.')
            plots.save(fig,folder/f'theta_over_sessions_K{k}',pdf)
    with PdfPages(folder/'theta_distributions.pdf') as pdf:
        for k in core.REPORT_K:
            fig,axes=plots.shell(f'K={k}: distribution of theta by cluster and mouse',1,3,size=(19,6.5),
                                 note='Cluster boundaries along theta show whether K-means splits a continuous path or separate modes.')
            bins=np.linspace(0,np.pi/2,31);valid=table[table.angle_valid&table.eligible]
            for c in range(1,k+1):
                axes[0,0].hist(valid.theta_rad[valid[f'cluster_K{k}'].eq(c)],bins=bins,color=plots.COLORS[c-1],alpha=.8,label=f'C{c}')
            axes[0,0].set_xticks(ticks,tick_labels);axes[0,0].set_xlabel('theta (deg)');axes[0,0].set_ylabel('Sessions');axes[0,0].legend(fontsize=8);axes[0,0].set_title('Pooled, stacked by cluster')
            rng=np.random.default_rng(3)
            for m,mouse in enumerate(mice):
                g=valid[valid.subject.eq(mouse)]
                axes[0,1].scatter(g.theta_rad,m+rng.uniform(-.2,.2,len(g)),c=[plots.COLORS[c-1] for c in g[f'cluster_K{k}']],s=28)
            axes[0,1].set_yticks(range(len(mice)),mice);axes[0,1].set_xticks(ticks,tick_labels);axes[0,1].set_xlabel('theta (deg)');axes[0,1].set_title('Per mouse (color = cluster)')
            for c in range(1,k+1):
                g=valid[valid[f'cluster_K{k}'].eq(c)]
                axes[0,2].scatter(g.theta_rad,g.off_plane_share,color=plots.COLORS[c-1],s=28,label=f'C{c}')
            axes[0,2].set_xticks(ticks,tick_labels);axes[0,2].set_xlabel('theta (deg)');axes[0,2].set_ylabel('WSLS + dynamic share of |z|^2')
            axes[0,2].set_title('Mass outside the sensory-action plane');axes[0,2].legend(fontsize=8)
            plots.footer(fig,'Off-plane share = (z_wsls^2 + z_dynamic^2) / |z|^2. Without SD scaling these coordinates are usually near zero.')
            plots.save(fig,folder/f'theta_distributions_K{k}',pdf)
    (folder/'README.md').write_text('# Continuous strategy index\n\ntheta = atan2(g+_action, g+_sensory) per session (0 = pure sensory, pi/2 = pure action history). '
        'theta is undefined (NaN, angle_valid = False) when both sensory and action positive gains are zero. off_plane_share is the fraction of the gain vector\'s squared length carried by WSLS + dynamic; '
        'when it is large theta is an incomplete summary. Figures: theta across window_id per mouse, theta distributions by cluster and mouse, and theta against off-plane share. '
        'See 08_scaling_sensitivity for the K-means vs theta-only K-means agreement. Descriptive only; theta and the clusters come from the same gains.\n')


def analysis(out, results, raw_root, replicates):
    for folder in FOLDERS:(out/folder).mkdir(parents=True)
    raw,gains,trials,pred_audit,paired_audit,paired,sources=data.collect(results)
    trials,rt_audit,raw_sources=data.raw_behavior(trials,raw_root);sources.update(raw_sources)
    # Identical inputs to the M5 Ward run.
    ward_gains=pd.read_csv(WARD/'01_clustering_input/signed_feature_values.csv')
    pd.testing.assert_frame_equal(raw[data.IDS].reset_index(drop=True),ward_gains[data.IDS])
    np.testing.assert_allclose(gains,ward_gains[list(core.FEATURES)].to_numpy(),rtol=0,atol=1e-12)
    sources[str((WARD/'01_clustering_input/signed_feature_values.csv').resolve())]=data.sha(WARD/'01_clustering_input/signed_feature_values.csv')
    geom,candidates,selection,draws,loo,init,best=core.clustering(gains,raw.subject.to_numpy(),replicates=replicates)
    ks=list(core.REPORT_K)
    if not set(ks).issubset(candidates):
        raise ValueError('The report requires distinct K2, K3, K4 and K5 partitions')
    input_dir=out/'01_clustering_input';audit_dir=out/'06_audit';tables=out/'05_cluster_tables';k_dir=out/'03_number_of_clusters'
    for name,values in [('signed_feature_values',gains),('positive_feature_values',geom.positive),('clustering_feature_values',geom.z)]:
        pd.concat([raw[data.IDS],pd.DataFrame(values,columns=core.FEATURES)],axis=1).to_csv(input_dir/f'{name}.csv',index=False)
    raw.to_csv(input_dir/'window_metrics_parameters.csv',index=False)
    trials.to_csv(audit_dir/'reaction_time_trials.csv',index=False)
    pred_audit.to_csv(audit_dir/'prediction_input_audit.csv',index=False)
    paired_audit.to_csv(audit_dir/'paired_test_trial_audit.csv',index=False)
    paired.to_csv(audit_dir/'paired_test_trial_losses.csv',index=False)
    rt_audit.to_csv(tables/'reaction_time_input_audit.csv',index=False)
    np.save(input_dir/'clustering_matrix.npy',geom.z);np.save(input_dir/'euclidean_distances.npy',core.distance_matrix(geom.z[geom.eligible]))
    pd.DataFrame(dict(feature=core.FEATURES,denominator=geom.scale,mean_positive_gain=geom.positive.mean(axis=0),
                      global_sample_sd_not_used=geom.positive.std(axis=0,ddof=1),
                      negative_clamped_count=np.sum(gains<0,axis=0))).to_csv(input_dir/'feature_scaling.csv',index=False)
    row_audit=raw[data.IDS].assign(largest_positive_gain=geom.norm,final_maximum=geom.z.max(axis=1),final_l2_norm=np.linalg.norm(geom.z,axis=1),
                                 eligible=geom.eligible,positive_coordinate_count=np.sum(geom.positive>0,axis=1),
                                 theta_rad=geom.theta,off_plane_share=geom.off_plane_share)
    row_audit.to_csv(input_dir/'session_normalization_audit.csv',index=False)
    unresolved=raw.loc[~geom.eligible,data.IDS].assign(cluster_label=0,reason='All four positive gains are zero')
    unresolved.to_csv(input_dir/'unresolved_sessions.csv',index=False)
    pd.DataFrame(dict(subject=list(data.COUNTS),n_sessions=[int(raw.subject.eq(m).sum()) for m in data.COUNTS],
                      n_unresolved=[int((~geom.eligible & raw.subject.eq(m).to_numpy()).sum()) for m in data.COUNTS])).to_csv(input_dir/'unresolved_summary.csv',index=False)
    pd.DataFrame(dict(feature=core.FEATURES,label=core.LABELS,formula=core.FORMULAS,
                      reduced_model=core.REDUCED,full_model=core.FULL,
                      raw_units='nats/trial',clustering_units='nats/trial (no normalization)',selected=True)).to_csv(input_dir/'feature_manifest.csv',index=False)
    pd.DataFrame(gains,columns=core.FEATURES).corr().to_csv(input_dir/'raw_feature_correlations.csv')
    labels=pd.concat([raw[data.IDS].assign(variant=NAME,K=k,cluster_label=candidates[k]) for k in ks],ignore_index=True)
    all_labels=pd.concat([raw[data.IDS].assign(K=k,cluster_label=lab) for k,lab in candidates.items()],ignore_index=True)
    labels.to_csv(out/'selected_session_clusters.csv',index=False)
    all_labels.to_csv(out/'02_cluster_labels/all_candidate_labels.csv',index=False)
    selection.to_csv(k_dir/'k_selection.csv',index=False);selection[selection.K.isin(ks)].to_csv(out/'02_cluster_labels/candidate_summary.csv',index=False)
    draws.to_csv(k_dir/'subsample_stability.csv',index=False);loo.to_csv(k_dir/'leave_one_mouse_out.csv',index=False)
    init.to_csv(k_dir/'initialization_sensitivity.csv',index=False)
    print(f'Default K={core.DEFAULT_K}; best silhouette K={best}; unresolved={int((~geom.eligible).sum())}',flush=True)
    plots.save(plots.k_figure(selection,raw,geom,candidates,best,core.DEFAULT_K),k_dir/'k_selection')
    plots.save(plots.normalization_figure(raw,gains,geom),input_dir/'normalization_audit')
    fig,axes=plots.shell('Sensitivity to omitting each mouse',1,1,size=(11,6),note='K-means refitted on remaining mice; ARI compares assignments on retained sessions.')
    for subject,g in loo.groupby('omitted_mouse'):axes[0,0].plot(g.K,g.ari,'o-',label=subject)
    axes[0,0].set_ylabel('ARI');axes[0,0].set_xlabel('K');axes[0,0].legend();plots.save(fig,k_dir/'leave_one_mouse_out')
    observed=behavior.interpretation_metrics(trials);observed.to_csv(tables/'observed_session_metrics.csv',index=False)
    report(raw,gains,geom,labels,trials,observed,out)
    for k in ks:
        ll = labels[labels.K.eq(k)].reset_index(drop=True)
        with plots.singleton_note(ll):
            sequences.run(behavior.attach(trials, ll), ll, out/f'04_clusters_K{k}/sequence_performance')
    ll3=labels[labels.K.eq(3)].reset_index(drop=True);tagged=behavior.attach(trials,ll3)
    followup.run(tagged,ll3,out/'07_hypothesis_followup')
    rt_audit.to_csv(out/'07_hypothesis_followup/tables/raw_session_audit.csv',index=False)
    sensitivity.run(raw,gains,labels,out/'08_scaling_sensitivity')
    strategy_angle(raw,geom,labels,out)
    ward_labels=WARD/'selected_session_clusters.csv'
    sources[str(ward_labels.resolve())]=data.sha(ward_labels)
    sensitivity.historical(labels,ward_labels,out/'07_comparison_to_ward_m5')
    l2_labels=L2/'selected_session_clusters.csv'
    sources[str(l2_labels.resolve())]=data.sha(l2_labels)
    linf_labels=LINF/'selected_session_clusters.csv'
    sources[str(linf_labels.resolve())]=data.sha(linf_labels)
    sensitivity.compare_run(labels,l2_labels,out/'07_comparison_to_l2_kmeans_m5','unit-L2','l2')
    sensitivity.compare_run(labels,linf_labels,out/'07_comparison_to_linf_kmeans_m5','L-inf','linf')
    sensitivity.what_clusters_follow(raw,gains,labels,{'unit L2':l2_labels,'L-inf':linf_labels},out/'07_comparison_to_linf_kmeans_m5')
    protocol=dict(name=NAME,features=list(core.FEATURES),formulas=list(core.FORMULAS),
                  n_sessions=len(raw),n_unresolved=int((~geom.eligible).sum()),n_trials=len(trials),
                  n_common_evaluated_test_trials=int(paired.common_evaluated.sum()),
                  normalization=dict(clamp='max(0, signed gain)',column_scale='None (all coordinates in nats/trial; SD_global not used)',
                                     row_scale='None',
                                     zero_rows='Unresolved: retained as label 0, excluded from clustering',
                                     weak_rows='Norms exported; no arbitrary reliability cutoff or claim of gain uncertainty'),
                  clustering=dict(method='sklearn KMeans (Lloyd) on positive gains in nats/trial, no normalization',n_init=core.N_INIT,random_state=core.SEED,
                                  sensitivity='Spherical K-means (cosine, renormalized centroids) and theta-only K-means in 08_scaling_sensitivity',
                                  label_numbering='C1 = highest mean positive sensory gain (session-weighted), descending; ties by mean z sensory, then first session'),
                  k_selection=dict(candidate_K=selection.K.tolist(),reported_K=ks,default_K=core.DEFAULT_K,best_silhouette_K=best,
                                   metrics='Euclidean and cosine silhouette, Davies-Bouldin (Euclidean), Calinski-Harabasz, inertia',
                                   stability_replicates=replicates,subsample_fraction=.8,seed=core.SEED),
                  strategy_index='theta = atan2(g+_action, g+_sensory); NaN when both are zero',
                  block_age_K=list(BLOCK_AGE_K),
                  cohort=dict(data.COUNTS), full_model=core.FULL, reduced_models=dict(zip(core.FEATURES, core.REDUCED)),
                  scores='Mean paired test-choice NLL of the reduced model minus the full model on the common five-model evaluated mask',
                  behavioral_scoring='Full model evaluation mask for descriptive choice summaries, full timeline retained',
                  annotations='All parameters and observed behavior are descriptive, never used in distances or K selection',
                  singletons='; '.join(f'K{k} C{c} is one session' for k,g in labels.groupby('K') for c,n in g.groupby('cluster_label').size().items() if n==1),
                  outputs='PDF figures; PNG copies only for the two exploration strategy figures',
                  caveats=['Gains are predictive contrasts, not additive strategy fractions','Clamping pools negative and zero estimates',
                           'Without row normalization, clusters reflect gain magnitude as well as strategy','Without SD scaling, WSLS and dynamic coordinates are small, so distances are dominated by sensory and action',
                           'Overlapping training windows/sessions and behavioral events are dependent','No trial bootstrap uncertainty was estimated'],
                  versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__))
    json_write(out/'02_cluster_labels/protocol.json',protocol)
    return protocol, sources


def mapped(relative):
    """Where a Ward-run PDF lives in this run; None if not applicable to K-means."""
    parts = relative.parts
    if relative.name == 'ward_dendrogram.pdf':
        return None
    if relative.name == 'K3_7_reaction_time_shared_bins.pdf':
        return 'k3_merged'
    if parts[0] == '07_comparison_to_frozen':
        return [Path('07_comparison_to_ward_m5/ward_m5_vs_raw_kmeans_counts.pdf')]
    name = relative.name.replace('ward_sequence_', 'kmeans_sequence_').replace('ward_cluster_', 'kmeans_cluster_')
    relative = relative.with_name(name)
    if parts[0] == '10_all_clusters_block_age_and_sequences':
        return [Path(f'{parts[0]}_K{k}', *relative.parts[1:]) for k in BLOCK_AGE_K]
    return [relative]


def validate_figures(output, protocol):
    """Every Ward-run PDF has its counterpart; report page counts are checked."""
    rows = []
    for path in sorted(WARD.rglob('*.pdf')):
        relative = path.relative_to(WARD)
        targets = mapped(relative)
        if targets is None:
            rows.append(dict(ward_figure=str(relative), kmeans_figure='', adaptation='Omitted: K-means has no merge tree'))
            continue
        if targets == 'k3_merged':
            rows.append(dict(ward_figure=str(relative), kmeans_figure='04_clusters_K3/K3_6_reaction_time.pdf',
                             adaptation='K3 uses the K5 layout: shared-bin RT means and binwise tests are on page 6'))
            continue
        for target in targets:
            if not (output / target).is_file():
                raise RuntimeError(f'Missing counterpart of Ward figure {relative}: {target}')
            rows.append(dict(ward_figure=str(relative), kmeans_figure=str(target),
                             adaptation='Same layout; unnormalized K-means labels (C1 = highest mean sensory gain)'))
    pd.DataFrame(rows).to_csv(output / 'figure_coverage.csv', index=False)
    stray = [str(p.relative_to(output)) for p in output.rglob('*') if p.suffix.lower() in {'.png', '.svg'} and p.parent.name != 'exploration']
    if stray:
        raise RuntimeError(f'PNG/SVG files were produced: {stray[:5]}')
    pdfs = {str(path.relative_to(output)): len(PdfReader(path).pages)
            for path in sorted(output.rglob('*.pdf'))}
    expected = {'07_hypothesis_followup/hypothesis_followup_all_clusters.pdf': 8,
                '09_strategy_angle/theta_over_sessions.pdf': len(core.REPORT_K),
                '09_strategy_angle/theta_distributions.pdf': len(core.REPORT_K)}
    for k in BLOCK_AGE_K:
        expected[f'10_all_clusters_block_age_and_sequences_K{k}/all_clusters_block_age_and_sequence_report.pdf'] = 10 + k
    for k in protocol['k_selection']['reported_K']:
        folder = f'04_clusters_K{k}'
        expected[f'{folder}/K{k}_report.pdf'] = 8 if k in RENDERER_K else 6
        seq = f'{folder}/sequence_performance'
        expected[f'{seq}/kmeans_sequence_overview.pdf'] = k
        expected[f'{seq}/kmeans_sequence_context_overview.pdf'] = 3
        expected[f'{seq}/kmeans_sequence_by_cluster.pdf'] = 3 * k
        for cluster in range(1, k+1):
            expected[f'{seq}/kmeans_cluster_{cluster}_sequence_performance.pdf'] = 3
        if k in RENDERER_K:
            expected[f'{folder}/K{k}_updated_pages_5_to_8.pdf'] = 4
    for name, count in expected.items():
        if pdfs.get(name) != count:
            raise RuntimeError(f'{name}: expected {count} pages, found {pdfs.get(name)}')
    dimensions = lambda pdf: [(float(p.mediabox.width), float(p.mediabox.height)) for p in pdf.pages]
    # Same figures as the published L-inf run (itself checked against unit-L2): names, page counts and page sizes.
    renamed = {'07_comparison_to_l2_kmeans_m5/l2_vs_linf_kmeans_counts.pdf': '07_comparison_to_l2_kmeans_m5/l2_vs_raw_kmeans_counts.pdf',
               '07_comparison_to_ward_m5/ward_m5_vs_linf_kmeans_counts.pdf': '07_comparison_to_ward_m5/ward_m5_vs_raw_kmeans_counts.pdf'}
    for path in sorted(LINF.rglob('*.pdf')):
        name = str(path.relative_to(LINF)); name = renamed.get(name, name)
        if name not in pdfs:
            raise RuntimeError(f'Missing counterpart of L-inf figure: {name}')
        a, b = dimensions(PdfReader(path)), dimensions(PdfReader(output / name))
        if len(a) != len(b):
            raise RuntimeError(f'{name}: {len(b)} pages, L-inf run has {len(a)}')
        np.testing.assert_allclose(b, a, atol=.01, rtol=0, err_msg=name)
    return pdfs


def write_readme(output, protocol):
    selection = protocol['k_selection']
    (output / 'README.md').write_text(f"""# M5 unique-contribution clustering: no normalization + K-means

Run from the repository root with `python -B -m post_analysis.m5_raw_kmeans`.

Same inputs as the M5 zero-anchored Ward run (`Version2_ward is the best/`):
{protocol['n_sessions']} held-out sessions across MC06, MC07, MC08 and YH24LG, and four
paired contrasts in nats per test trial. For the full model A and reduced models
F/D/C/B (each without one mechanism), the gain of mechanism k is
NLL(reduced without k) - NLL(full), averaged over the trials evaluated by all five
models: sensory = L(F) - L(A), action = L(D) - L(A), WSLS = L(C) - L(A),
dynamic = L(B) - L(A). The signed gains are checked against the Ward run's
`signed_feature_values.csv`.

What differs from Ward:
- g+ = max(g, 0). Sessions with sum g+ = 0 are Unresolved (label 0) and excluded.
  Unresolved sessions: {protocol['n_unresolved']} (see `01_clustering_input/unresolved_*.csv`).
- No division by SD_global: all four coordinates are nats/trial. No row normalization either: K-means receives g+ directly,
  so clusters reflect gain magnitude as well as strategy.
- sklearn K-means on z, n_init=50, fixed seed. K = 2, 3, 4, 5 reported; K = 3 is the default target
  (best silhouette K = {selection['best_silhouette_K']}). Spherical K-means and theta-only K-means are sensitivity checks.
- Clusters are numbered by descending mean positive sensory gain: C1 has the highest sensory average.
- theta = atan2(g+_action, g+_sensory): 0 = pure sensory, pi/2 = pure action history.
- Without SD scaling, WSLS and dynamic gains are small, so the distances are dominated by
  sensory vs action history. `09_strategy_angle` reports how much of each vector lies outside that plane.

Folders (same layout as the unit-L2 run; PDF only, except two PNG copies in `exploration/`):
- `01_clustering_input`: signed, positive and clustering features (positive = clustering input), distances, theta, unresolved sessions.
- `02_cluster_labels`, `03_number_of_clusters`: candidate K=2–8 labels, silhouette/Davies–Bouldin/inertia, stability,
  initialization and mouse-removal checks. No dendrogram (K-means has no tree).
- `04_clusters_K2..K5/`: full reports with sequence supplements; K3/K4/K5 share the K5 poster/Illustrator layout
  (8 pages, same page sizes). Page 5 psychometrics: all / neutral / short / long block with all clusters superimposed.
- `05_cluster_tables`, `06_audit`: tables and the trial-level audit.
- `07_comparison_to_l2_kmeans_m5`: agreement with the unit-L2 K-means labels.
- `07_comparison_to_linf_kmeans_m5`: agreement with the L-inf labels, and whether clusters follow theta, magnitude or mouse.
- `07_comparison_to_ward_m5`: agreement with the M5 Ward labels. `07_hypothesis_followup`: K3 follow-ups.
- `08_scaling_sensitivity`: SD-scaled vs unscaled geometries (all K-means), spherical and theta-only K-means.
- `09_strategy_angle`: theta across sessions per mouse and its distribution by cluster.
- `10_all_clusters_block_age_and_sequences_K3/_K4/_K5`: the all-cluster block-age and sequence report for each K.
- `figure_coverage.csv` maps every Ward-run PDF to its counterpart; `completion.json` records page counts.

Single-session clusters: {protocol['singletons'] or 'no single-session clusters'}. Figures carry an n=1 note
when one occurs.

The clustering is descriptive and does not measure trial-level gain uncertainty. Post-clustering
behavior describes the same sessions that defined the clusters.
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
    if not WARD.is_dir():
        parser.error(f'M5 Ward reference run not found: {WARD}')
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
            for k in BLOCK_AGE_K:
                ll = labels[labels.K.eq(k)]
                with plots.singleton_note(ll):
                    block_age.run(trials, ll, stage, args.block_bootstrap, args.scan_bootstrap, k)
            from . import block_age_single_page, exploration_alpha, exploration_hazard, exploration_star_gains, exploration_strategy
            with plots.singleton_note(labels[labels.K.eq(5)]):
                folder = stage / '10_all_clusters_block_age_and_sequences_K5'
                single = block_age_single_page.make(folder, 5)
                readme = folder / 'README.md'
                readme.write_text(readme.read_text().rstrip('\n') + f'\n\n`{single.name}`: page 12 as one enlarged page; same tables, no grid, window centres 4-19.\n')
                for module in (exploration_hazard, exploration_alpha, exploration_star_gains, exploration_strategy):
                    module.run(stage)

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
                   default_K=protocol['k_selection']['default_K'], best_silhouette_K=protocol['k_selection']['best_silhouette_K'], pdf_pages=pdfs, sha256=hashes))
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
