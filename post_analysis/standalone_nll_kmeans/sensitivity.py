"""Normalization sensitivity and comparisons with the published M5 runs; every fresh clustering uses the same K-means."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist
from scipy.stats import chi2_contingency
from sklearn.metrics import adjusted_rand_score, silhouette_score
from .core import FEATURES, LABELS, KEYS, normalize, kmeans, spherical_kmeans, order_by_sensory
from . import plots as p


def cramers_v(subjects,labels):
    table=pd.crosstab(subjects,labels)
    if min(table.shape)<2:return 0.
    return float(np.sqrt(chi2_contingency(table,correction=False)[0]/(table.to_numpy().sum()*(min(table.shape)-1))))


PRIMARY='l1_share'


def coordinates(nll,subjects):
    """Primary per-session L1 share of q = exp(-L), plus row-only and unnormalized alternatives."""
    g=normalize(nll);q=g.positive
    result={'l1_share':g.z,
            'rowlinf_q':q/q.max(axis=1,keepdims=True),
            'rowl2_q':q/np.linalg.norm(q,axis=1,keepdims=True),
            'raw_nll':np.asarray(nll,float).copy(),
            'raw_q':q.copy()}
    legacy=np.zeros_like(np.asarray(nll,float))
    for subject in np.unique(subjects):
        ix=np.asarray(subjects)==subject;a=np.asarray(nll,float)[ix];sd=a.std(axis=0,ddof=1);sd[sd<=1e-8]=1
        legacy[ix]=np.clip((a-a.mean(axis=0))/sd,-3,3)
    result['within_mouse_z']=legacy
    return result


def run(raw,gains,labels,out):
    out.mkdir(parents=True,exist_ok=True);coords=coordinates(gains,raw.subject)
    # Keep common nonzero-session population for fair ARI comparisons.
    active=normalize(gains).eligible;rows=[];records=[];share=[];etas=[]
    ks=sorted(labels.K.unique())
    all_labels={}
    pos=normalize(gains).positive[active];zp=normalize(gains).z[active]
    theta=normalize(gains).theta[active]
    for name,z in coords.items():
        zz=z[active]
        totals=np.array([np.sum(pdist(zz[:,j,None],metric='sqeuclidean')) for j in range(4)])
        for j in range(4):share.append(dict(scaling=name,feature=FEATURES[j],distance_share=totals[j]/totals.sum() if totals.sum() else np.nan))
        for k in ks:
            ref=labels[labels.K.eq(k)].cluster_label.to_numpy()[active]
            lab=order_by_sensory(kmeans(zz,k).labels_,pos,zp);all_labels[(name,k)]=lab
            rows.append(dict(scaling=name,K=k,ari_to_primary=adjusted_rand_score(ref,lab),silhouette=silhouette_score(zz,lab),
                             mouse_cramers_v=cramers_v(raw.subject[active].to_numpy(),lab),sizes='/'.join(str(np.sum(lab==c)) for c in range(1,k+1))))
            records.append(raw.loc[active,KEYS].assign(scaling=name,K=k,cluster_label=lab))
            for j in range(4):
                x=gains[active,j];total=np.sum((x-x.mean())**2)
                between=sum(np.sum(lab==c)*(x[lab==c].mean()-x.mean())**2 for c in np.unique(lab))
                etas.append(dict(scaling=name,K=k,feature=FEATURES[j],eta_squared=between/total if total else np.nan))
    # Algorithm variants on the primary geometry (scaling held fixed).
    for name,make in [('spherical_kmeans',lambda k:spherical_kmeans(zp,k)),
                      ('theta_only_kmeans',lambda k:kmeans(np.nan_to_num(theta,nan=np.pi)[:,None],k).labels_)]:
        for k in ks:
            ref=labels[labels.K.eq(k)].cluster_label.to_numpy()[active]
            lab=order_by_sensory(make(k),pos,zp);all_labels[(name,k)]=lab
            rows.append(dict(scaling=name,K=k,ari_to_primary=adjusted_rand_score(ref,lab),silhouette=silhouette_score(zp,lab),
                             mouse_cramers_v=cramers_v(raw.subject[active].to_numpy(),lab),sizes='/'.join(str(np.sum(lab==c)) for c in range(1,k+1))))
            records.append(raw.loc[active,KEYS].assign(scaling=name,K=k,cluster_label=lab))
    summary=pd.DataFrame(rows);budget=pd.DataFrame(share)
    summary.to_csv(out/'scaling_sensitivity_summary.csv',index=False);budget.to_csv(out/'feature_distance_share.csv',index=False)
    pd.concat(records,ignore_index=True).to_csv(out/'labels_by_scaling.csv',index=False)
    pd.DataFrame(etas).to_csv(out/'cluster_separation_eta_squared.csv',index=False)
    folder_a=out/'worry_a_between_mouse_offsets';folder_b=out/'worry_b_feature_magnitudes'
    variants=list(coords)+['spherical_kmeans','theta_only_kmeans']
    fig,axes=p.shell('K-means sensitivity: mouse composition across normalizations and algorithms',len(ks),len(variants),size=(34,4*len(ks)+2),
                     note='Geometry variants use the same K-means (n_init=50, fixed seed); clusters numbered by descending mean sensory share.')
    for row,k in enumerate(ks):
        for col,name in enumerate(variants):
            lab=all_labels[(name,k)]
            t=pd.crosstab(pd.Series(lab),pd.Series(raw.subject[active].to_numpy())).reindex(range(1,k+1),fill_value=0)
            p.matrix(axes[row,col],t,t.columns,[f'C{c}' for c in range(1,k+1)],f'{name} / K={k}',0,None,'Blues','.0f')
    p.footer(fig,'Mouse association is descriptive. Subject-specific clusters are not automatically invalid and are not prevented by the algorithm.')
    p.save(fig,folder_a/'A1_mouse_composition')
    fig,axes=p.shell('K-means sensitivity: partition agreement with the primary L1-share K-means',1,1,size=(12,6),note='Adjusted Rand index is invariant to label numbering.')
    for name in variants:
        s=summary[summary.scaling.eq(name)];axes[0,0].plot(s.K,s.ari_to_primary,'o-',label=name)
    axes[0,0].set_xticks(ks);axes[0,0].set_xlabel('K');axes[0,0].set_ylabel('ARI to L1-share K-means (primary)');axes[0,0].legend(fontsize=9)
    p.save(fig,folder_a/'A2_primary_vs_alternative_agreement')
    fig,axes=p.shell('K=3: primary vs alternative session counts',1,len(variants)-1,size=(33,6),
                     note='Rows are primary clusters; columns are alternative labels (also numbered by descending mean sensory share).')
    primary=labels[labels.K.eq(3)].cluster_label.to_numpy()[active]
    for ax,name in zip(axes[0],[name for name in variants if name!=PRIMARY]):
        counts=pd.crosstab(pd.Series(primary),pd.Series(all_labels[(name,3)])).reindex(index=range(1,4),columns=range(1,4),fill_value=0)
        p.matrix(ax,counts,[f'Alt C{c}' for c in range(1,4)],[f'Primary C{c}' for c in range(1,4)],name,0,None,'Blues','.0f')
    p.save(fig,folder_a/'A2_primary_vs_alternative_counts')
    fig,axes=p.shell('Which coordinates contribute to squared Euclidean distance?',1,1,size=(12,6),note='Pairwise squared-distance totals in each actual clustering space; no claim of equal contributions after any normalization.')
    bottom=np.zeros(len(coords));names=list(coords)
    for j,feature in enumerate(FEATURES):
        vals=budget[budget.feature.eq(feature)].set_index('scaling').reindex(names).distance_share.to_numpy()
        axes[0,0].bar(names,vals,bottom=bottom,label=LABELS[j],color=p.COLORS[j]);bottom+=vals
    axes[0,0].set_ylabel('Share of total squared distance');axes[0,0].legend(fontsize=9,ncol=2);axes[0,0].tick_params(axis='x',rotation=15)
    p.save(fig,folder_b/'B1_distance_share')
    fig,axes=p.shell('K-means on raw NLL (no normalization), viewed in nats/trial',1,4,size=(18,6),note='K=3 alternative labels from the raw_nll geometry; compare with B3 (primary share clusters).')
    alternative=all_labels[('raw_nll',3)]
    for j,ax in enumerate(axes[0]):
        ax.boxplot([gains[active,j][alternative==c] for c in (1,2,3)],tick_labels=['C1','C2','C3']);ax.axhline(np.log(2),color='.6',ls=':');ax.set_title(LABELS[j]);ax.set_ylabel('Held-out NLL (nats/trial)')
    p.save(fig,folder_b/'B2_raw_nats_clustering')
    fig,axes=p.shell('Primary L1-share K-means groups, viewed in raw NLL',1,4,size=(18,6),note='K=3 primary labels; these are the original held-out NLLs before exp(-L) and the per-session share.')
    primary=labels[labels.K.eq(3)].cluster_label.to_numpy()[active]
    for j,ax in enumerate(axes[0]):
        ax.boxplot([gains[active,j][primary==c] for c in (1,2,3)],tick_labels=['C1','C2','C3']);ax.axhline(np.log(2),color='.6',ls=':');ax.set_title(LABELS[j]);ax.set_ylabel('Held-out NLL (nats/trial)')
    p.save(fig,folder_b/'B3_primary_clusters_in_raw_nats')
    (out/'protocol.json').write_text(json.dumps(dict(primary=PRIMARY,variants=variants,clustering='K-means (n_init=50, fixed seed) for every geometry variant; spherical K-means and theta-only K-means on the primary geometry',
        population=int(active.sum()),within_mouse_z='raw NLL, within-mouse sample SD and centering, clip +/-3; comparison only (uses column statistics, unlike the primary)'),indent=2)+'\n')
    (out/'README.md').write_text('# Normalization and algorithm sensitivity\n\nAll geometry variants use the same K-means (n_init=50, fixed seed) on all 128 sessions, so only the coordinates differ. The primary geometry is l1_share: w = exp(-L) / sum exp(-L) per session. rowlinf_q and rowl2_q divide q = exp(-L) by its per-session maximum or L2 norm instead (also row-only). raw_nll clusters the four NLLs with no normalization (session difficulty included); raw_q clusters q likewise. within_mouse_z (centering and SD within each mouse, clip +/-3) uses column statistics and is a comparison only. spherical_kmeans (cosine assignment, renormalized centroids) and theta_only_kmeans (1-D K-means on the share angle theta) hold the primary geometry fixed and change only the algorithm/input. Labels are local to each partition. ARI does not depend on cluster numbering. Cramer V quantifies descriptive mouse association. Distance shares use actual squared coordinate differences. Separation eta-squared is computed on the raw NLLs and is descriptive.\n')


def historical(labels,path,out):
    old=pd.read_csv(path);out.mkdir(parents=True,exist_ok=True);rows=[];tables=[]
    for k in sorted(set(old.K)&set(labels.K)):
        a=old[old.K.eq(k)][KEYS+['cluster_label']].rename(columns={'cluster_label':'old_cluster'})
        b=labels[labels.K.eq(k)][KEYS+['cluster_label']]
        t=a.merge(b,on=KEYS,how='outer',validate='one_to_one',indicator=True)
        rows_in_both = t._merge.eq('both')
        shared = int(rows_in_both.sum())
        old_only = int(t._merge.eq('left_only').sum())
        m5_only = int(t._merge.eq('right_only').sum())
        t = t.loc[rows_in_both]
        t=t[t.cluster_label.gt(0) & t.old_cluster.gt(0)]
        if t.empty:raise ValueError(f'No shared resolved sessions for K={k}')
        counts=pd.crosstab(t.old_cluster,t.cluster_label).reindex(index=range(1,k+1),columns=range(1,k+1),fill_value=0)
        ri,ci=linear_sum_assignment(-counts.to_numpy())
        rows.append(dict(K=k,ari_to_ward_m5=adjusted_rand_score(t.old_cluster,t.cluster_label),n_sessions=len(t), n_shared=shared, n_ward_only=old_only, n_kmeans_only=m5_only, n_shared_unresolved=shared-len(t),
                         best_matched_sessions=int(counts.to_numpy()[ri,ci].sum())))
        tables.append((k,counts))
    pd.DataFrame(rows).to_csv(out/'label_agreement_with_ward_m5.csv',index=False)
    fig,axes=p.shell('M5 zero-anchored Ward (column SD + row L2) vs standalone-NLL share K-means labels',1,len(tables),size=(6*len(tables),6),
                     note='Same 128 sessions; different inputs (M5 unique-contribution gains vs standalone-model NLLs). Ward clusters numbered by size; share clusters by descending mean sensory share.')
    for ax,(k,t),r in zip(axes[0],tables,rows):
        p.matrix(ax,t,[f'K-means C{c}' for c in t.columns],[f'Ward C{c}' for c in t.index],f'K={k}: ARI={r["ari_to_ward_m5"]:.2f}',0,None,'Blues','.0f')
    p.save(fig,out/'ward_m5_vs_nll_share_kmeans_counts')
    (out/'README.md').write_text('Read-only label comparison to the M5 zero-anchored Ward analysis (Version2_ward is the best). Only its selected_session_clusters.csv is read. The sessions are identical, but the inputs differ: Ward clusters M5 unique-contribution gains (column SD, row L2), this run clusters per-session exp(-NLL) shares of four standalone models with K-means. Cluster numbering is independent. ARI does not depend on numbering.\n')


def compare_run(labels,path,out,other,slug):
    """Read-only comparison with another published K-means run on the same sessions."""
    old=pd.read_csv(path);out.mkdir(parents=True,exist_ok=True);rows=[];tables=[];moved=[]
    for k in sorted(labels.K.unique()):
        a=old[old.K.eq(k)][KEYS+['window_id','cluster_label']].rename(columns={'cluster_label':f'{slug}_cluster'})
        t=a.merge(labels[labels.K.eq(k)][KEYS+['cluster_label']],on=KEYS,validate='one_to_one').rename(columns={'cluster_label':'share_cluster'})
        if len(t)!=len(a):raise ValueError(f'{other} and standalone-NLL sessions differ')
        ref=t[f'{slug}_cluster'];tables.append((k,pd.crosstab(ref,t.share_cluster).reindex(index=range(1,k+1),columns=range(1,k+1),fill_value=0)))
        rows.append({'K':k,f'ari_to_{slug}':adjusted_rand_score(ref,t.share_cluster),'n_sessions':len(t),'same_label':int(ref.eq(t.share_cluster).sum())})
        moved.append(t[ref.ne(t.share_cluster)].assign(K=k))
    pd.DataFrame(rows).to_csv(out/f'label_agreement_with_{slug}_kmeans.csv',index=False)
    pd.concat(moved).to_csv(out/'sessions_with_different_labels.csv',index=False)
    fig,axes=p.shell(f'M5 {other} K-means vs standalone-NLL share K-means labels',1,len(tables),size=(6*len(tables),6),
                     note='Same sessions, seed and K-means; different inputs (M5 unique-contribution gains vs standalone NLL shares). M5 runs: C1 = highest sensory gain; this run: C1 = highest sensory share.')
    for ax,(k,t),r in zip(axes[0],tables,rows):
        p.matrix(ax,t,[f'Share C{c}' for c in t.columns],[f'{other} C{c}' for c in t.index],f'K={k}: ARI={r[f"ari_to_{slug}"]:.2f}',0,None,'Blues','.0f')
    p.save(fig,out/f'{slug}_vs_nll_share_kmeans_counts')
    (out/'README.md').write_text(f'Read-only comparison with the published M5 {other} K-means labels. Same sessions and K-means settings; the M5 run clusters unique-contribution gains, this run clusters standalone-model NLL shares.\n')


def what_clusters_follow(raw,nll,labels,paths,out):
    """Eta-squared of the share angle theta and of session difficulty (mean NLL), and mouse association."""
    g=normalize(nll);ok=g.eligible&np.isfinite(g.theta);rows=[]
    frames={'standalone NLL share':labels,**{n:pd.read_csv(path) for n,path in paths.items()}}
    difficulty=np.asarray(nll,float).mean(axis=1)
    for run_name,frame in frames.items():
        for k in sorted(labels.K.unique()):
            lab=raw[KEYS].merge(frame[frame.K.eq(k)][KEYS+['cluster_label']],on=KEYS,validate='one_to_one').cluster_label.to_numpy()[ok]
            row=dict(run=run_name,K=k,n_sessions=int(ok.sum()),mouse_cramers_v=cramers_v(raw.subject.to_numpy()[ok],lab))
            for name,x in [('theta_eta_squared',g.theta[ok]),('sensory_share_eta_squared',g.z[ok,0]),('mean_nll_eta_squared',difficulty[ok])]:
                row[name]=sum(np.sum(lab==c)*(x[lab==c].mean()-x.mean())**2 for c in np.unique(lab))/np.sum((x-x.mean())**2)
            rows.append(row)
    table=pd.DataFrame(rows);table.to_csv(out/'what_clusters_follow.csv',index=False)
    fig,axes=p.shell('What do the clusters follow?',1,3,size=(18,6),note='Share of session-to-session variance explained by cluster label; same 128 sessions for every run. Theta and mean NLL come from the standalone-model NLLs.')
    for ax,(col,title) in zip(axes[0],[('theta_eta_squared','Share angle theta (action vs sensory)'),('mean_nll_eta_squared','Session difficulty (mean of four NLLs)'),('mouse_cramers_v','Mouse identity')]):
        for name,t in table.groupby('run',sort=False):ax.plot(t.K,t[col],'o-',label=name)
        ax.set_title(title);ax.set_xlabel('K');ax.set_xticks(sorted(labels.K.unique()));ax.set_ylim(0,1.02);ax.set_ylabel("Cramer's V" if 'mouse' in col else 'Eta squared')
    axes[0,0].legend(fontsize=9)
    p.save(fig,out/'what_clusters_follow')
