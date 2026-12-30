"""Audited staged publication: K-means on per-session exp(-NLL) shares of four standalone models."""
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

NAME='sliding_window_pattern_exploration_standalone_nll_l1share_kmeans_four_models'
ROOT=data.BASE/'pooled/clustering'
DEFAULT_OUT=ROOT/NAME
L2=ROOT/'sliding_window_pattern_exploration_zero_anchored_rowl2_kmeans_four_features_m5'
LINF=ROOT/'sliding_window_pattern_exploration_zero_anchored_rowlinf_kmeans_four_features_m5'
RAW=ROOT/'sliding_window_pattern_exploration_zero_anchored_raw_kmeans_four_features_m5'
WARD=ROOT/'Version2_ward is the best'/'sliding_window_pattern_exploration_zero_anchored_colstd_rowl2_ward_four_features_m5'
FOLDERS=['01_clustering_input','02_cluster_labels','03_number_of_clusters','05_cluster_tables','06_audit',
         '07_comparison_to_ward_m5','07_comparison_to_l2_kmeans_m5','07_comparison_to_linf_kmeans_m5','07_comparison_to_raw_kmeans_m5','07_hypothesis_followup','08_scaling_sensitivity','09_strategy_angle']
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
    for model in core.ANNOTATION_MODELS:
        for r in raw.to_dict('records'):
            def value(name):
                return r.get(f'param__{model}__{name}', np.nan)
            result={key:r[key] for key in data.IDS};result['model']=model
            result['test_nll_on_common_trials']=r['nll__'+model]
            result['common_mask']='four standalone models' if model in core.STANDALONE else 'five M5 models'
            if np.isfinite(value('w')):
                result.update(noise_sd_08=np.sqrt(value('w')*.8**2+value('s0')**2),
                              noise_sd_17=np.sqrt(value('w')*1.7**2+value('s0')**2),decision_bias_kappa=value('kappa'))
            if np.isfinite(value('alpha')):
                result['history_alpha']=value('alpha');result['history_mean_update_lag']=1/value('alpha')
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
    cols=[c for c in f if c not in data.IDS+['model','common_mask']]
    tagged.groupby(['K','cluster_label','subject','model'])[cols].median().to_csv(tables/'selected_functional_parameter_profiles.csv')
    parameters=[]
    for k,ll in labels.groupby('K'):
        group=raw.merge(ll[core.KEYS+['cluster_label']],on=core.KEYS,validate='one_to_one')
        for c,g in group[group.cluster_label.gt(0)].groupby('cluster_label'):
            for column in raw.filter(regex='^(param__|nll__|m5_gain__)'):
                values=g[column]
                parameters.append(dict(K=k,cluster_label=c,feature=column,median=values.median(),q25=values.quantile(.25),q75=values.quantile(.75)))
    pd.DataFrame(parameters).to_csv(tables/'model_parameter_profiles.csv',index=False)


def report(raw,gains,geom,labels,trials,observed,out):
    nll=gains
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
                       ('nll_profiles_equal_mouse',pd.concat(raw_profiles)),('behavior_profile_support',pd.DataFrame(support)),
                       ('behavior_profiles_equal_mouse',pd.concat(beh_profiles)),('session_heatmap_order',pd.concat(orders)),
                       ('reaction_time_binned',pd.concat(bins)),('choice_behavior_binned',pd.concat(choices)),
                       ('behavior_contrasts_by_mouse',pd.DataFrame(contrasts))]:
        frame.to_csv(tables/f'{name}.csv',index=False)
    return pd.DataFrame(pages)


def strategy_angle(raw,geom,labels,out):
    """Continuous sensory-vs-action index theta on the shares; descriptive, same sessions as the clusters."""
    import matplotlib.pyplot as plt
    folder=out/'09_strategy_angle'
    table=raw[data.IDS].assign(sensory_share=geom.z[:,0],action_share=geom.z[:,1],
                               theta_rad=geom.theta,theta_deg=np.degrees(geom.theta),angle_valid=np.isfinite(geom.theta),
                               off_plane_share=geom.off_plane_share,likelihood_total=geom.norm,eligible=geom.eligible)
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
    mice=list(plots.MOUSE_MARKERS)
    lo,hi=np.floor(table.theta_deg.min())-1,np.ceil(table.theta_deg.max())+1
    with PdfPages(folder/'theta_over_sessions.pdf') as pdf:
        for k in core.REPORT_K:
            fig,axes=plots.shell(f'K={k}: sensory-vs-action share angle theta across held-out sessions',2,2,size=(17,11),
                                 note='theta = atan2(w_action, w_sensory) on the exp(-NLL) shares. 45 deg = equal fit; below = sensory model fits better, above = action-history model fits better. Colored by cluster (C1 = highest mean sensory share).')
            for ax,mouse in zip(axes.flat,mice):
                g=table[table.subject.eq(mouse)].sort_values('window_id')
                ax.plot(g.window_id,g.theta_deg,color='.75',lw=1,zorder=1)
                for c in range(1,k+1):
                    h=g[g[f'cluster_K{k}'].eq(c)]
                    ax.scatter(h.window_id,h.theta_deg,color=plots.COLORS[c-1],s=36,zorder=2,label=f'C{c}',
                               edgecolors=np.where(h.off_plane_share.gt(np.median(table.off_plane_share)),'black','none'))
                ax.axhline(45,color='.5',ls=':',lw=1);ax.set_ylim(lo,hi)
                ax.set_title(mouse);ax.set_xlabel('window_id (held-out session order)');ax.set_ylabel('theta (deg)')
                ax.legend(fontsize=8,frameon=False,ncol=k)
            plots.footer(fig,'Black outline: WSLS + dynamic share of |w|^2 above its median across sessions (theta, a 2-D index, summarizes those sessions less well).\nDescriptive: theta is computed from the same shares that define the clusters.')
            plots.save(fig,folder/f'theta_over_sessions_K{k}',pdf)
    with PdfPages(folder/'theta_distributions.pdf') as pdf:
        for k in core.REPORT_K:
            fig,axes=plots.shell(f'K={k}: distribution of theta by cluster and mouse',1,3,size=(19,6.5),
                                 note='Cluster boundaries along theta show whether K-means splits a continuous path or separate modes.')
            bins=np.linspace(lo,hi,31);valid=table[table.angle_valid&table.eligible]
            for c in range(1,k+1):
                axes[0,0].hist(valid.theta_deg[valid[f'cluster_K{k}'].eq(c)],bins=bins,color=plots.COLORS[c-1],alpha=.8,label=f'C{c}')
            axes[0,0].axvline(45,color='.4',ls=':');axes[0,0].set_xlabel('theta (deg)');axes[0,0].set_ylabel('Sessions');axes[0,0].legend(fontsize=8);axes[0,0].set_title('Pooled, by cluster')
            rng=np.random.default_rng(3)
            for m,mouse in enumerate(mice):
                g=valid[valid.subject.eq(mouse)]
                axes[0,1].scatter(g.theta_deg,m+rng.uniform(-.2,.2,len(g)),c=[plots.COLORS[c-1] for c in g[f'cluster_K{k}']],s=28)
            axes[0,1].axvline(45,color='.4',ls=':');axes[0,1].set_yticks(range(len(mice)),mice);axes[0,1].set_xlabel('theta (deg)');axes[0,1].set_title('Per mouse (color = cluster)')
            for c in range(1,k+1):
                g=valid[valid[f'cluster_K{k}'].eq(c)]
                axes[0,2].scatter(g.theta_deg,g.off_plane_share,color=plots.COLORS[c-1],s=28,label=f'C{c}')
            axes[0,2].set_xlabel('theta (deg)');axes[0,2].set_ylabel('WSLS + dynamic share of |w|^2')
            axes[0,2].set_title('Weight outside the sensory-action plane');axes[0,2].legend(fontsize=8)
            plots.footer(fig,'Off-plane share = (w_wsls^2 + w_dynamic^2) / |w|^2. With four equal shares it is 0.5; lower means sensory/action fit better than WSLS/dynamic.')
            plots.save(fig,folder/f'theta_distributions_K{k}',pdf)
    (folder/'README.md').write_text('# Continuous strategy index\n\ntheta = atan2(w_action, w_sensory) per session on the exp(-NLL) shares (45 deg = sensory and action-history models fit equally; below 45 the sensory model fits better). '
        'off_plane_share is the fraction of |w|^2 carried by the WSLS and dynamic shares (0.5 when all four fit equally). likelihood_total = sum of q = exp(-NLL), the per-session total divided out. '
        'Figures: theta across window_id per mouse, theta distributions by cluster and mouse, and theta against off-plane share. '
        'See 08_scaling_sensitivity for the K-means vs theta-only K-means agreement. Descriptive only; theta and the clusters come from the same shares.\n')


def analysis(out, results, raw_root, replicates):
    for folder in FOLDERS:(out/folder).mkdir(parents=True)
    raw,nll,trials,pred_audit,paired_audit,paired,sources=data.collect(results)
    trials,rt_audit,raw_sources=data.raw_behavior(trials,raw_root);sources.update(raw_sources)
    # Same 128 sessions as the M5 runs: the M5 gains rebuilt here must reproduce the Ward run's table.
    ward_path=WARD/'01_clustering_input/signed_feature_values.csv'
    ward_gains=pd.read_csv(ward_path)
    pd.testing.assert_frame_equal(raw[data.IDS].reset_index(drop=True),ward_gains[data.IDS])
    np.testing.assert_allclose(raw[[f'm5_gain__{f}' for f in core.M5_FEATURES]].to_numpy(),
                               ward_gains[list(core.M5_FEATURES)].to_numpy(),rtol=0,atol=1e-12)
    sources[str(ward_path.resolve())]=data.sha(ward_path)
    geom,candidates,selection,draws,loo,init,best=core.clustering(nll,raw.subject.to_numpy(),replicates=replicates)
    ks=list(core.REPORT_K)
    if not set(ks).issubset(candidates):
        raise ValueError('The report requires distinct K2, K3, K4 and K5 partitions')
    input_dir=out/'01_clustering_input';audit_dir=out/'06_audit';tables=out/'05_cluster_tables';k_dir=out/'03_number_of_clusters'
    for name,values in [('nll_feature_values',nll),('likelihood_feature_values',geom.positive),('clustering_feature_values',geom.z)]:
        pd.concat([raw[data.IDS],pd.DataFrame(values,columns=core.FEATURES)],axis=1).to_csv(input_dir/f'{name}.csv',index=False)
    raw.to_csv(input_dir/'window_metrics_parameters.csv',index=False)
    trials.to_csv(audit_dir/'reaction_time_trials.csv',index=False)
    pred_audit.to_csv(audit_dir/'prediction_input_audit.csv',index=False)
    paired_audit.to_csv(audit_dir/'paired_test_trial_audit.csv',index=False)
    paired.to_csv(audit_dir/'paired_test_trial_losses.csv',index=False)
    rt_audit.to_csv(tables/'reaction_time_input_audit.csv',index=False)
    np.save(input_dir/'clustering_matrix.npy',geom.z);np.save(input_dir/'euclidean_distances.npy',core.distance_matrix(geom.z[geom.eligible]))
    pd.DataFrame(dict(feature=core.FEATURES,model=core.STANDALONE,column_denominator=geom.scale,
                      mean_nll=nll.mean(axis=0),mean_likelihood_q=geom.positive.mean(axis=0),mean_share=geom.z.mean(axis=0),
                      sessions_best_model=[int(np.sum(nll.argmin(axis=1)==j)) for j in range(4)],
                      sessions_worse_than_chance=np.sum(nll>np.log(2),axis=0))).to_csv(input_dir/'feature_scaling.csv',index=False)
    row_audit=raw[data.IDS].assign(mean_nll=nll.mean(axis=1),best_model=[core.FEATURES[j] for j in nll.argmin(axis=1)],
                                 nll_range=nll.max(axis=1)-nll.min(axis=1),likelihood_total=geom.norm,
                                 share_sum=geom.z.sum(axis=1),share_max=geom.z.max(axis=1),share_min=geom.z.min(axis=1),
                                 n_common_test_trials=raw.n_common_test_trials,eligible=geom.eligible,
                                 theta_rad=geom.theta,off_plane_share=geom.off_plane_share)
    row_audit.to_csv(input_dir/'session_normalization_audit.csv',index=False)
    if not np.allclose(geom.z.sum(axis=1),1,atol=1e-12,rtol=0):
        raise ValueError('Per-session shares do not sum to 1')
    unresolved=raw.loc[~geom.eligible,data.IDS].assign(cluster_label=0,reason='Non-finite NLL')
    unresolved.to_csv(input_dir/'unresolved_sessions.csv',index=False)
    pd.DataFrame(dict(subject=list(data.COUNTS),n_sessions=[int(raw.subject.eq(m).sum()) for m in data.COUNTS],
                      n_unresolved=[int((~geom.eligible & raw.subject.eq(m).to_numpy()).sum()) for m in data.COUNTS])).to_csv(input_dir/'unresolved_summary.csv',index=False)
    pd.DataFrame(dict(feature=core.FEATURES,label=core.LABELS,model=core.STANDALONE,
                      raw_units='nats/trial (mean held-out NLL on the four-model common mask)',
                      clustering_units='share of exp(-NLL) within the session (sums to 1)',selected=True)).to_csv(input_dir/'feature_manifest.csv',index=False)
    pd.DataFrame(nll,columns=core.FEATURES).corr().to_csv(input_dir/'raw_feature_correlations.csv')
    labels=pd.concat([raw[data.IDS].assign(variant=NAME,K=k,cluster_label=candidates[k]) for k in ks],ignore_index=True)
    all_labels=pd.concat([raw[data.IDS].assign(K=k,cluster_label=lab) for k,lab in candidates.items()],ignore_index=True)
    labels.to_csv(out/'selected_session_clusters.csv',index=False)
    all_labels.to_csv(out/'02_cluster_labels/all_candidate_labels.csv',index=False)
    selection.to_csv(k_dir/'k_selection.csv',index=False);selection[selection.K.isin(ks)].to_csv(out/'02_cluster_labels/candidate_summary.csv',index=False)
    draws.to_csv(k_dir/'subsample_stability.csv',index=False);loo.to_csv(k_dir/'leave_one_mouse_out.csv',index=False)
    init.to_csv(k_dir/'initialization_sensitivity.csv',index=False)
    print(f'Default K={core.DEFAULT_K}; best silhouette K={best}; unresolved={int((~geom.eligible).sum())}',flush=True)
    plots.save(plots.k_figure(selection,raw,geom,candidates,best,core.DEFAULT_K),k_dir/'k_selection')
    plots.save(plots.normalization_figure(raw,nll,geom),input_dir/'normalization_audit')
    fig,axes=plots.shell('Sensitivity to omitting each mouse',1,1,size=(11,6),note='K-means refitted on remaining mice; ARI compares assignments on retained sessions.')
    for subject,g in loo.groupby('omitted_mouse'):axes[0,0].plot(g.K,g.ari,'o-',label=subject)
    axes[0,0].set_ylabel('ARI');axes[0,0].set_xlabel('K');axes[0,0].legend();plots.save(fig,k_dir/'leave_one_mouse_out')
    observed=behavior.interpretation_metrics(trials);observed.to_csv(tables/'observed_session_metrics.csv',index=False)
    report(raw,nll,geom,labels,trials,observed,out)
    for k in ks:
        ll = labels[labels.K.eq(k)].reset_index(drop=True)
        with plots.singleton_note(ll):
            sequences.run(behavior.attach(trials, ll), ll, out/f'04_clusters_K{k}/sequence_performance')
    ll3=labels[labels.K.eq(3)].reset_index(drop=True);tagged=behavior.attach(trials,ll3)
    followup.run(tagged,ll3,out/'07_hypothesis_followup')
    rt_audit.to_csv(out/'07_hypothesis_followup/tables/raw_session_audit.csv',index=False)
    sensitivity.run(raw,nll,labels,out/'08_scaling_sensitivity')
    strategy_angle(raw,geom,labels,out)
    ward_labels=WARD/'selected_session_clusters.csv'
    sources[str(ward_labels.resolve())]=data.sha(ward_labels)
    sensitivity.historical(labels,ward_labels,out/'07_comparison_to_ward_m5')
    others={'unit-L2':(L2,'l2','07_comparison_to_l2_kmeans_m5'),'L-inf':(LINF,'linf','07_comparison_to_linf_kmeans_m5'),
            'raw (no normalization)':(RAW,'raw','07_comparison_to_raw_kmeans_m5')}
    for other,(folder,slug,dest) in others.items():
        path=folder/'selected_session_clusters.csv';sources[str(path.resolve())]=data.sha(path)
        sensitivity.compare_run(labels,path,out/dest,other,slug)
    sensitivity.what_clusters_follow(raw,nll,labels,{f'M5 {n}':f/'selected_session_clusters.csv' for n,(f,_,_) in others.items()},
                                     out/'07_comparison_to_linf_kmeans_m5')
    protocol=dict(name=NAME,features=list(core.FEATURES),models=dict(zip(core.FEATURES,core.STANDALONE)),
                  n_sessions=len(raw),n_unresolved=int((~geom.eligible).sum()),n_trials=len(trials),
                  n_common_evaluated_test_trials=int(paired.common_evaluated.sum()),
                  n_common_evaluated_test_trials_m5=int(paired.common_evaluated_m5.sum()),
                  normalization=dict(input='Mean held-out test NLL (nats/trial) of each standalone model on the trials evaluated by all four; no gains, no reference model',
                                     transform='q = exp(-NLL): geometric-mean probability of the observed choices (higher = better)',
                                     row_scale='Per session only: w = q / sum(q) (L1 share; sums to 1)',
                                     column_scale='None (no z-score, no SD, no mean subtraction across or within sessions)',
                                     clamp='None'),
                  clustering=dict(method='sklearn KMeans (Lloyd) on the per-session shares w',n_init=core.N_INIT,random_state=core.SEED,
                                  sensitivity='Row L2 / L-inf of q, raw NLL, raw q, within-mouse z (comparison only), spherical and theta-only K-means in 08_scaling_sensitivity',
                                  label_numbering='C1 = highest mean sensory share (session-weighted), descending; ties by mean sensory q, then first session'),
                  k_selection=dict(candidate_K=selection.K.tolist(),reported_K=ks,default_K=core.DEFAULT_K,best_silhouette_K=best,
                                   metrics='Euclidean and cosine silhouette, Davies-Bouldin (Euclidean), Calinski-Harabasz, inertia',
                                   stability_replicates=replicates,subsample_fraction=.8,seed=core.SEED),
                  strategy_index='theta = atan2(w_action, w_sensory); 45 deg = equal fit',
                  block_age_K=list(BLOCK_AGE_K),
                  cohort=dict(data.COUNTS), m5_models_for_annotation=list(core.M5_MODELS),
                  session_check='M5 contrasts rebuilt from the same windows reproduce the M5 Ward signed_feature_values.csv to 1e-12',
                  behavioral_scoring='M5 full model evaluation mask for descriptive choice summaries, full timeline retained (identical to the M5 runs)',
                  annotations='All parameters and observed behavior are descriptive, never used in distances or K selection',
                  singletons='; '.join(f'K{k} C{c} is one session' for k,g in labels.groupby('K') for c,n in g.groupby('cluster_label').size().items() if n==1),
                  outputs='PDF figures; PNG copies only for the two exploration strategy figures',
                  caveats=['Shares are relative standalone fit within a session, not unique contributions or strategy-use probabilities',
                           'The three history models overlap (all capture choice repetition), so their shares move together',
                           'A shift that raises all four NLLs of a session equally cancels; differences between models remain',
                           'Each model includes a lapse; scores mix mechanism, lapse and calibration',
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
        return [Path('07_comparison_to_ward_m5/ward_m5_vs_nll_share_kmeans_counts.pdf')]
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
                             adaptation='Same layout; standalone-NLL share K-means labels (C1 = highest mean sensory share)'))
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
    for slug in ('linf', 'raw'):
        if not (output / f'07_comparison_to_{slug}_kmeans_m5/{slug}_vs_nll_share_kmeans_counts.pdf').is_file():
            raise RuntimeError(f'Missing comparison with the M5 {slug} run')
    renamed = {'07_comparison_to_l2_kmeans_m5/l2_vs_linf_kmeans_counts.pdf': '07_comparison_to_l2_kmeans_m5/l2_vs_nll_share_kmeans_counts.pdf',
               '07_comparison_to_ward_m5/ward_m5_vs_linf_kmeans_counts.pdf': '07_comparison_to_ward_m5/ward_m5_vs_nll_share_kmeans_counts.pdf'}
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
    (output / 'README.md').write_text(f"""# Standalone-model NLL clustering: per-session exp(-NLL) shares + K-means

Run from the repository root with `OMP_NUM_THREADS=1 python -B -m post_analysis.standalone_nll_kmeans`.

A new, additional analysis; every other clustering run is unchanged. Same {protocol['n_sessions']} held-out sessions as the
M5 runs (MC06, MC07, MC08, YH24LG). The M5 contrasts rebuilt from the same windows reproduce the M5 Ward
`signed_feature_values.csv`, so sessions and trials match the other runs exactly.

## Input: no gains

Per session, the mean held-out test NLL (nats/trial) of four standalone models. Each model is the only mechanism
predicting choice (plus its lapse). All four use the trials evaluated by all four models.

| Coordinate | Model |
|---|---|
| Sensory | `M0_sensory_v1` |
| Action history | `Extended_action_v1` (no sensory) |
| WSLS history | `Extended_WSLS_v1` (no sensory) |
| Dynamic context | `Pure_dynamic_block_length_v1` (no sensory) |

## Normalization: per session only

- q_k = exp(-L_k): the geometric-mean probability model k gave the observed choices. Higher = better, so the sensory
  model (usually the lowest NLL) gets the largest value instead of the smallest.
- w_k = q_k / (q_sensory + q_action + q_WSLS + q_dynamic): shares that sum to 1 in each session (L1). Equal fit = 0.25 each.
- No column scaling, z-score or mean subtraction, no clamping and no reference model. A shift that raises all four
  NLLs of a session by the same amount cancels; the differences between models are kept.

## Clustering

sklearn K-means on w, n_init=50, fixed seed. K = 2, 3, 4, 5 reported; K = 3 is the default target
(best silhouette K = {selection['best_silhouette_K']}). Clusters are numbered by descending mean sensory share (C1 = highest).
theta = atan2(w_action, w_sensory): 45 deg = sensory and action-history models fit equally.

## Folders (same figure set as the M5 K-means runs; PDF only, except two PNG copies in `exploration/`)

- `01_clustering_input`: `nll_feature_values.csv` (raw NLL), `likelihood_feature_values.csv` (q), `clustering_feature_values.csv` (w),
  distances, per-session audit (best model, mean NLL, share sums), feature summary.
- `02_cluster_labels`, `03_number_of_clusters`: candidate K=2–8 labels, silhouette/Davies–Bouldin/inertia, stability,
  initialization and mouse-removal checks.
- `04_clusters_K2..K5/`: full reports with sequence supplements; K3/K4/K5 share the K5 poster/Illustrator layout. Page 3 shows
  raw NLL per model; page 4 shows raw NLL and w per session (K5 adds q).
- `05_cluster_tables`, `06_audit`: tables and the trial-level audit (per-model and common-mask trial counts).
- `07_comparison_to_ward_m5`, `07_comparison_to_l2_kmeans_m5`, `07_comparison_to_linf_kmeans_m5`, `07_comparison_to_raw_kmeans_m5`:
  agreement with the published M5 clusterings (different input, same sessions); `what_clusters_follow` (in the L-inf folder)
  shows how much each run's labels follow theta, session difficulty and mouse. `07_hypothesis_followup`: K3 follow-ups.
- `08_scaling_sensitivity`: row L2 / L-inf of q, raw NLL, raw q, within-mouse z (comparison only), spherical and theta-only K-means.
- `09_strategy_angle`: theta across sessions per mouse and by cluster.
- `10_all_clusters_block_age_and_sequences_K3/_K4/_K5`: the all-cluster block-age and sequence report for each K.
- `exploration/`: M5/M2 hazard and history-alpha parameters, star and M5 gains, and strategy sequences, all grouped by these clusters.
- `figure_coverage.csv` maps every M5 Ward-run PDF to its counterpart; `completion.json` records page counts and hashes.

Single-session clusters: {protocol['singletons'] or 'no single-session clusters'}. Figures carry an n=1 note
when one occurs.

## Cautions

Shares are relative standalone fit, not unique contributions or strategy-use probabilities. The three history models overlap
(all capture choice repetition), so their shares tend to move together. Each model includes a lapse. Behavior figures use the
M5 full model's choice mask and timeline, exactly as in the M5 runs, and describe the same sessions that defined the clusters.
No trial-level uncertainty of the NLLs is estimated.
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
        parser.error(f'Another standalone-NLL report may be running: {lock}')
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
