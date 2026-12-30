"""Report figures for K-means on per-session exp(-NLL) shares of four standalone models (PDF only)."""
from contextlib import contextmanager
from pathlib import Path
from matplotlib.figure import Figure
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from .core import FEATURES, LABELS, FORMULAS, KEYS, STANDALONE
from post_analysis.zero_anchored_ward import behavior as bh

COLORS = ['#4477AA','#EE6677','#228833','#AA3377','#CCBB44','#66CCEE','#EE7733','#777777']
MOUSE_MARKERS = {'MC06':'o','MC07':'s','MC08':'^','YH24LG':'D'}
plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
                     'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})


def shell(title, rows=1, cols=1, size=None, note=''):
    fig,axes=plt.subplots(rows,cols,figsize=size or (6*cols,4*rows+1.4),squeeze=False)
    # Reserve physical space for tick labels, axis labels and two-line footnotes.
    bottom=max(.12,1.1/fig.get_size_inches()[1])
    fig.subplots_adjust(left=.075,right=.97,top=.86,bottom=bottom,hspace=.50,wspace=.35)
    fig.suptitle(title,x=.055,y=.975,ha='left',fontsize=17,weight='bold')
    if note:
        fig.text(.055,.92,note,fontsize=9,color='.3',va='top')
    return fig,axes


def footer(fig,text):
    fig.text(.055,.025,text,fontsize=8,color='.3',va='bottom')


@contextmanager
def singleton_note(labels):
    """Mark every figure saved inside the context when a cluster holds one session."""
    counts=labels[labels.cluster_label.gt(0)].groupby('cluster_label').size()
    note='; '.join(f'C{c}: n=1 session (outlier, no between-session variability)' for c in counts.index[counts.eq(1)])
    original=Figure.savefig
    def savefig(fig,*args,**kwargs):
        if not getattr(fig,'_singleton_marked',False):
            fig.text(.995,.997,note,ha='right',va='top',fontsize=9,color='#b00020');fig._singleton_marked=True
        return original(fig,*args,**kwargs)
    if note:Figure.savefig=savefig
    try:yield
    finally:Figure.savefig=original


def save(fig,path,pdf=None,svg=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    # PDF only by request; the svg argument is accepted for call compatibility.
    fig.savefig(path.with_suffix('.pdf'),facecolor='white')
    if pdf is not None:
        pdf.savefig(fig,facecolor='white')
    plt.close(fig)


def means_equal_mouse(frame,columns):
    return frame.groupby(['cluster_label','subject'])[columns].mean().groupby('cluster_label').mean()


def matrix(ax,arr,xlabels,ylabels,title,vmin=None,vmax=None,cmap='viridis',fmt='.2f',annotate=False):
    a=np.asarray(arr,float)
    im=ax.imshow(a,aspect='auto',cmap=cmap,vmin=vmin,vmax=vmax)
    ax.set_xticks(range(len(xlabels)),xlabels,rotation=20,ha='right',fontsize=9)
    ax.set_yticks(range(len(ylabels)),ylabels)
    ax.set_title(title,loc='left',fontsize=11)
    if a.size <= 100 or annotate:
        for (i,j),v in np.ndenumerate(a):
            ax.text(j,i,format(v,fmt) if np.isfinite(v) else 'NA',ha='center',va='center',fontsize=6 if a.size>100 else 9,
                    bbox=dict(facecolor='white',edgecolor='none',alpha=.6,pad=1))
    return im


def k_figure(selection,raw,geom,labels,best,target=3):
    fig,ax=shell(f'K-means on standalone-NLL shares: cluster-count diagnostics (default K={target}, best silhouette K={best})',2,3,size=(18,11),
                note=f'K=2..8 shown; K=2,3,4,5 are reported. K={target} is the predefined target. A candidate partition is not evidence of discrete states.')
    s=selection
    ax[0,0].plot(s.K,s.silhouette,'o-',label='Euclidean');ax[0,0].plot(s.K,s.silhouette_cosine,'s--',label='Cosine')
    ax[0,0].set_ylabel('Silhouette');ax[0,0].set_title('Separation of share profiles');ax[0,0].legend(fontsize=8)
    ax[0,1].plot(s.K,s.stability_ari_median,'o-');ax[0,1].fill_between(s.K,s.stability_ari_q10,s.stability_ari_q90,alpha=.2)
    ax[0,1].set_ylabel('ARI');ax[0,1].set_title('80% subsets: median and 10-90% range')
    ax[0,2].plot(s.K,s.calinski_harabasz,'o-');ax[0,2].set_title('Calinski-Harabasz');ax[0,2].set_ylabel('Score')
    ax[1,0].plot(s.K,s.davies_bouldin,'o-');ax[1,0].set_title('Davies-Bouldin (lower is better)')
    sizes=[np.bincount(labels[k])[1:].min() for k in s.K]
    ax[1,1].plot(s.K,sizes,'o-');ax[1,1].set_title('Smallest cluster');ax[1,1].set_ylabel('Sessions')
    ax[1,2].plot(s.K,s.inertia,'o-');ax[1,2].set_title('K-means inertia (within-cluster SS)');ax[1,2].set_ylabel('Sum of squares')
    for a in ax.flat:
        a.set_xlabel('K');a.set_xticks(s.K);a.axvline(target,color='.6',ls=':',lw=1)
    footer(fig,'K-means: n_init=50, fixed seed. Subsets re-run K-means. These perturbations assess partition stability, not uncertainty in the estimated NLLs.\nMouse composition is audited separately; no requirement forces all mice into every group.')
    return fig


def normalization_figure(raw,nll,geom):
    fig,axes=shell('Standalone-model NLL to per-session shares: input and geometry audit',2,3,size=(17,10),
                   note='Coordinates: sensory | action history | WSLS history | dynamic context (four standalone models). Raw NLLs remain in the exported tables.')
    for k,label in enumerate(LABELS):
        axes[0,0].hist(nll[:,k],bins=20,alpha=.4,label=label)
        axes[0,1].hist(geom.positive[:,k],bins=20,alpha=.4,label=label)
    axes[0,0].set_title('Held-out NLL, L (lower = better)');axes[0,1].set_title('q = exp(-L): geometric-mean P(observed choice)')
    axes[0,0].set_xlabel('nats/trial');axes[0,1].set_xlabel('probability per trial')
    axes[0,0].legend(fontsize=8);axes[0,0].axvline(np.log(2),color='black',lw=.7);axes[0,1].axvline(.5,color='black',lw=.7)
    axes[0,2].bar(range(4),geom.z.mean(axis=0),color=COLORS[:4]);axes[0,2].set_xticks(range(4),LABELS,rotation=25,ha='right')
    axes[0,2].axhline(.25,color='.5',ls=':',lw=1);axes[0,2].set_title('Mean share w = q / sum(q) (equal fit = 0.25)');axes[0,2].set_ylabel('Share')
    for mouse,ix in raw.groupby('subject').groups.items():
        axes[1,0].scatter(raw.loc[ix,'test_rank'],nll[ix].mean(axis=1),s=22,label=mouse)
    axes[1,0].set_title('Session difficulty (removed by the per-session share)');axes[1,0].set_xlabel('Held-out session rank');axes[1,0].set_ylabel('Mean NLL of the four models (nats/trial)');axes[1,0].legend()
    for k,label in enumerate(LABELS):
        axes[1,1].hist(geom.z[:,k],bins=20,alpha=.45,label=label)
    axes[1,1].axvline(.25,color='black',lw=.7);axes[1,1].legend(fontsize=8);axes[1,1].set_title('Clustering coordinates w (each row sums to 1)');axes[1,1].set_xlabel('Share')
    axes[1,2].scatter(geom.z[:,0],geom.z[:,1],c=nll.mean(axis=1),cmap='viridis_r',s=25)
    axes[1,2].set_xlabel('Sensory share');axes[1,2].set_ylabel('Action history share');axes[1,2].set_title('Example projection; color = mean NLL (darker = harder)')
    footer(fig,'Per session only: q_k = exp(-L_k), w_k = q_k / sum_j q_j. No column scaling, no mean subtraction, no reference model and no clamping.\nA common additive shift of all four NLLs in a session cancels; differences between the models are kept. Black lines: chance (ln 2, 0.5).')
    return fig


def fingerprint(raw,nll,geom,ll,observed,k):
    active=ll.cluster_label.gt(0).to_numpy(); lab=ll.cluster_label.to_numpy()
    directions=pd.DataFrame(geom.z,columns=FEATURES).assign(subject=raw.subject,cluster_label=lab).loc[active]
    obs=observed.merge(ll[KEYS+['cluster_label']],on=KEYS,validate='one_to_one');obs=obs[obs.cluster_label.gt(0)]
    columns=['balanced_accuracy','choose_long','common_accuracy','rare_accuracy']
    a=means_equal_mouse(directions,list(FEATURES)).reindex(range(1,k+1))
    b=means_equal_mouse(obs,columns).reindex(range(1,k+1))
    fig,axes=shell(f'K={k}: cluster fingerprints',2,3,size=(18,11),
                   note='Cells average session values within each mouse, then average available mice equally. Clusters numbered by descending mean sensory share.')
    lo,hi=float(np.nanmin(a)),float(np.nanmax(a))
    matrix(axes[0,0],a,LABELS,[f'C{c}' for c in a.index],'Share of exp(-NLL), w (K-means input)',lo,hi,fmt='.3f')
    matrix(axes[0,1],b,['Balanced accuracy','P(long)','Common accuracy','Rare accuracy'],[f'C{c}' for c in b.index],'Observed behavior (descriptive)',0,1)
    counts=pd.crosstab(ll.cluster_label,ll.subject).reindex(range(1,k+1),fill_value=0)
    matrix(axes[0,2],counts,counts.columns,[f'C{c}' for c in counts.index],'Mouse/session support',0,None,'Blues','.0f')
    losses=pd.DataFrame(nll,columns=FEATURES).assign(subject=raw.subject,cluster_label=lab).loc[active]
    raw_means=means_equal_mouse(losses,list(FEATURES)).reindex(range(1,k+1))
    matrix(axes[1,0],raw_means,LABELS,[f'C{c}' for c in raw_means.index],
           'Held-out NLL per standalone model (nats/trial; lower = better)',float(np.nanmin(raw_means)),float(np.nanmax(raw_means)),'viridis_r','.3f')
    effects=['block_context_shift','rare_accuracy_cost','adjusted_rapid_S2L_recovery','adjusted_rapid_L2S_recovery']
    em=means_equal_mouse(obs,effects).reindex(range(1,k+1))*100
    matrix(axes[1,1],em,['Context shift','Common-rare gap','S2L recovery','L2S recovery'],
           [f'C{c}' for c in em.index],'Observed effects (percentage points)',-30,30,'RdBu_r','.1f')
    best=pd.DataFrame(dict(subject=raw.subject,cluster_label=lab,norm=nll.min(axis=1))).loc[active]
    nm=means_equal_mouse(best,['norm']).reindex(range(1,k+1))
    axes[1,2].bar(range(1,k+1),nm.norm,color=COLORS[:k]);axes[1,2].axhline(np.log(2),color='.5',ls=':',lw=1)
    axes[1,2].set_xticks(range(1,k+1),[f'C{c}' for c in range(1,k+1)])
    axes[1,2].set_title('Best standalone fit (equal-mouse mean)');axes[1,2].set_ylabel('Lowest of the four NLLs (nats/trial)')
    footer(fig,'Shares describe which standalone model predicts the held-out choices best, relative to the other three, within each session. They are not strategy-use probabilities\nor unique contributions (the history models overlap). Behavior is measured in the same held-out sessions and is not independent validation. Dotted line: ln 2 (chance).')
    all_observed=means_equal_mouse(obs,observed.select_dtypes('number').columns.tolist())
    return fig,a.reset_index().assign(K=k),all_observed.reset_index().assign(K=k)


def methods(k):
    fig=plt.figure(figsize=(16,11));fig.suptitle(f'K={k}: four standalone-model NLLs, per-session exp(-L) shares, K-means',x=.055,y=.965,ha='left',fontsize=19,weight='bold')
    sections=[
        ('1  Held-out NLL of four standalone models',
         'L(i,k) = mean held-out test NLL (nats/trial) of model k in session i, over the trials evaluated by all four models.\n'
         'No gains and no reference model: each model is the only mechanism predicting choice (plus its lapse).\n'
         + '\n'.join(f'{name}: {model}' for name,model in zip(LABELS,STANDALONE))),
        ('2  What the four fitted models represent',
         'M0 sensory: psychometric sensory model.   Extended action: delta-rule history of own choices, no sensory input.\n'
         'Extended WSLS: delta-rule win-stay/lose-shift history, no sensory input.   Pure dynamic: block-context belief, no sensory input.\n'
         'Each model was fitted independently on the same sliding windows (9 train, 3 validation, 1 test session).'),
        ('3  Per-session normalization (rows only)',
         'q(i,k) = exp(-L(i,k)): geometric-mean probability the model gave the observed choices; higher = better.\n'
         'w(i,k) = q(i,k) / sum_j q(i,j): shares that sum to 1 in each session (L1). Equal fit gives 0.25 each.\n'
         'No column scaling, no mean subtraction, no clamping. A shift that raises all four NLLs of a session equally cancels.\n'
         'theta(i) = atan2(w_action, w_sensory): 45 deg = equal sensory and action shares.'),
        ('4  Clustering and interpretation',
         'K-means on w (Euclidean), n_init = 50, fixed seed. Spherical (cosine) K-means is a sensitivity check.\n'
         'K=2..8 inspected with silhouette and Davies-Bouldin; K=2,3,4,5 reported; K=3 is the predefined target.\n'
         'Cluster numbers: C1 = highest mean sensory share, then descending.\n'
         'The three history models overlap (all capture choice repetition), so shares are relative standalone fit,\n'
         'not unique contributions. Raw NLLs are retained in every export.')]
    ys=[.88,.65,.47,.24]
    for (title,body),y in zip(sections,ys):
        fig.text(.055,y,title,fontsize=13,weight='bold',va='top')
        fig.text(.065,y-.035,body,fontsize=10.5,linespacing=1.6,va='top')
    return fig


def gain_details(raw,nll,ll,k):
    fig,axes=shell(f'K={k}: held-out NLL of each standalone model',1,4,size=(18,6.7),
                   note='Each point is one held-out session; markers identify mice. Black horizontal segments are pooled cluster medians.')
    rng=np.random.default_rng(11)
    for j,ax in enumerate(axes[0]):
        for c in range(1,k+1):
            for mouse,marker in MOUSE_MARKERS.items():
                ix=np.flatnonzero(ll.cluster_label.eq(c)&raw.subject.eq(mouse))
                ax.scatter(c+rng.uniform(-.15,.15,len(ix)),nll[ix,j],marker=marker,color=COLORS[c-1],s=25,alpha=.8,
                           label=mouse if c==1 else None)
            vals=nll[ll.cluster_label.eq(c),j]
            ax.plot([c-.2,c+.2],[np.median(vals)]*2,color='black',lw=2)
        ax.axhline(np.log(2),color='.4',ls=':');ax.set_xticks(range(1,k+1),[f'C{c}' for c in range(1,k+1)])
        ax.set_title(LABELS[j]);ax.set_ylabel('Held-out NLL (nats/trial)')
    axes[0,0].legend(fontsize=8)
    footer(fig,'Lower NLL = better held-out prediction; dotted line = ln 2 (chance). These raw values are shown for interpretation; K-means receives the per-session shares of exp(-NLL).')
    return fig


def heatmap_order(geom,ll):
    """Cluster number, then the sensory-to-action share angle theta, then input order."""
    active=np.flatnonzero(geom.eligible)
    theta=np.nan_to_num(geom.theta,nan=np.pi)
    return np.array(sorted(active,key=lambda i:(ll.cluster_label.iloc[i],theta[i],i)),int)


def session_heatmap(raw,nll,geom,ll,k):
    order=heatmap_order(geom,ll)
    fig,axes=shell(f'K={k}: every session, standalone NLLs and clustering coordinates',1,3,size=(17,15),
                   note='Rows follow cluster number, then the sensory-to-action share angle theta within cluster.')
    im=matrix(axes[0,0],nll[order],LABELS,[],'Held-out NLL (nats/trial; lower = better)',float(nll.min()),float(nll.max()),'viridis_r')
    fig.colorbar(im,ax=axes[0,0],shrink=.4)
    im=matrix(axes[0,1],geom.z[order],LABELS,[],'Clustering coordinates: share of exp(-NLL)',float(geom.z.min()),float(geom.z.max()))
    fig.colorbar(im,ax=axes[0,1],shrink=.4)
    annotation=np.column_stack([ll.cluster_label.iloc[order],raw.subject.iloc[order].map({mouse:i for i,mouse in enumerate(MOUSE_MARKERS,1)}),raw.test_rank.iloc[order]])
    matrix(axes[0,2],annotation,['Cluster','Mouse code','Session rank'],[],'Mouse: 1=MC06, 2=MC07, 3=MC08, 4=YH24LG',fmt='.0f',annotate=True)
    for ax in axes[0]:
        ax.set_yticks(range(len(order)),[f'{raw.subject.iloc[i]} / {raw.test_rank.iloc[i]}' for i in order],fontsize=6)
        lab=ll.cluster_label.iloc[order].to_numpy()
        for y in np.flatnonzero(lab[1:]!=lab[:-1])+.5:
            ax.axhline(y,color='black',lw=1)
    footer(fig,'Left: raw NLL, darker = better fit. Middle: w = exp(-L) / sum exp(-L) within each session (rows sum to 1). No column scaling or z-scoring.')
    return fig,raw.iloc[order][KEYS+['test_rank']].assign(K=k,cluster_label=ll.cluster_label.iloc[order].to_numpy(),row=np.arange(len(order)))


def plot_psych(ax,g,k,title,records):
    for c in range(1,k+1):
        t=g[g.cluster_label.eq(c)]
        b=bh.binned(t,'choice_long')
        if b.empty: continue
        ax.errorbar(b.duration_s,b['mean'],yerr=b['sem'],fmt='o',color=COLORS[c-1],capsize=2,label=f'C{c} (n={len(t)})',ms=4)
        p=bh.psychometric(t)
        if p is not None:
            x=np.linspace(.15,2.35,200);ax.plot(x,bh.curve(x,*p),color=COLORS[c-1])
        records.append(b.assign(cluster_label=c,panel=title))
    ax.set_title(title);ax.set_ylim(-.03,1.03);ax.axhline(.5,color='.6',ls=':',lw=.8);ax.axvline(1.25,color='.6',ls=':',lw=.8)
    ax.set_xlabel('Duration (s)');ax.set_ylabel('P(choose long)');ax.legend(fontsize=7,frameon=False)


def plot_event(ax,events,k,title,value='correct',transition=True):
    rows=[]
    for c in range(1,k+1):
        g=events[events.cluster_label.eq(c)].dropna(subset=[value])
        if transition: g=bh.bridge_events(g,value)
        if g.empty: continue
        s=g.groupby('rel')[value].agg(['mean','sem','size']).reset_index()
        xx=np.arange(-20,20) if transition else np.arange(-2,3)
        ss=s.set_index('rel').reindex(xx)
        ax.plot(xx,ss['mean'],color=COLORS[c-1],label=f'C{c}',lw=1.5)
        ax.fill_between(xx,ss['mean']-ss['sem'],ss['mean']+ss['sem'],color=COLORS[c-1],alpha=.15)
        if g.bridge.any() and -1 in s.rel.values:
            ax.scatter([-1],[s.set_index('rel').loc[-1,'mean']],facecolors='white',edgecolors=COLORS[c-1],s=25,zorder=5)
        rows.append(s.assign(cluster_label=c,panel=title))
    ax.axvline(0,color='.4',ls='--',lw=.8);ax.set_title(title,fontsize=10)
    ax.set_xlabel('Trial relative to adjusted switch' if transition else 'Trial relative to rare stimulus')
    ax.set_ylabel('P(correct)' if value=='correct' else 'Reaction time (s)')
    ax.legend(frameon=False,fontsize=8)
    return rows


def choice_page(tagged,k,trans,rare):
    fig=plt.figure(figsize=(20,22));gs=fig.add_gridspec(5,12,left=.06,right=.98,top=.91,bottom=.07,hspace=.55,wspace=1.3)
    fig.suptitle(f'K={k}: observed choices, block transitions and rare stimuli',x=.055,ha='left',y=.98,fontsize=19,weight='bold')
    fig.text(.055,.95,'Psychometric points: four rank bins per category; fitted four-parameter logistic curves. Errors: pooled trial/event SEM.',fontsize=10)
    valid=tagged[tagged.choice_eligible];records=[]
    for j,(name,g) in enumerate([('All blocks',valid),('Short block',valid[valid.true_block.eq('S')]),('Long block',valid[valid.true_block.eq('L')])]):
        plot_psych(fig.add_subplot(gs[0,j*4:(j+1)*4]),g,k,name,records)
    for c in range(1,k+1):
        ax=fig.add_subplot(gs[1,(c-1)*12//k:c*12//k]);g=valid[valid.cluster_label.eq(c)]
        for block,ls in [('S','--'),('L','-')]:
            t=g[g.true_block.eq(block)];b=bh.binned(t,'choice_long')
            if b.empty: continue
            ax.errorbar(b.duration_s,b['mean'],yerr=b['sem'],fmt='o',color=COLORS[c-1],mfc='white' if block=='S' else COLORS[c-1],ms=4)
            p=bh.psychometric(t)
            if p is not None:
                x=np.linspace(.15,2.35,200);ax.plot(x,bh.curve(x,*p),color=COLORS[c-1],ls=ls,label=block)
            records.append(b.assign(cluster_label=c,panel='Within cluster block '+block))
        ax.axhline(.5,color='.6',ls=':');ax.axvline(1.25,color='.6',ls=':');ax.set_ylim(-.03,1.03)
        ax.set_title(f'C{c}: short vs long block');ax.set_xlabel('Duration (s)');ax.set_ylabel('P(long)');ax.legend(fontsize=8)
    for j,(kind,cat) in enumerate([('S2L',0),('S2L',1),('L2S',0),('L2S',1)]):
        ax=fig.add_subplot(gs[2+j//2,(j%2)*6:(j%2+1)*6])
        records.extend(plot_event(ax,trans[trans.kind.eq(kind)&trans.category_long.eq(cat)],k,f'{kind} / category {cat}'))
    for j,kind in enumerate(['rare_long','rare_short']):
        ax=fig.add_subplot(gs[4,j*6:(j+1)*6]);records.extend(plot_event(ax,rare[rare.kind.eq(kind)],k,kind,transition=False))
    footer(fig,'Observed held-out sessions; descriptive pooled summaries. Histories/events are built before filtering invalid responses.\nOpen switch markers at -1 copy the previous eligible matching-category trial; event windows overlap.')
    return fig,pd.concat(records,ignore_index=True)


def reaction_page(tagged,k):
    fig,axes=shell(f'K={k}: reaction time by stimulus duration',4,4,size=(21,20),
                   note='Mean +/- SEM across within-session means. Four rank bins within each category per cluster/condition; y scales vary by panel.')
    records=[]
    for ax,(name,mask) in zip(axes.flat,bh.rt_masks(tagged).items()):
        for c in range(1,k+1):
            t=tagged[mask&tagged.cluster_label.eq(c)&tagged.latency_eligible]
            b=bh.binned(t,'latency_s',session_weighted=True)
            if b.empty:continue
            ax.errorbar(b.duration_s,b['mean'],yerr=b['sem'],color=COLORS[c-1],fmt='o-',ms=3,capsize=2,label=f'C{c}')
            records.append(b.assign(K=k,cluster_label=c,condition=name))
        ax.set_title(name);ax.axvline(1.25,color='.6',ls=':',lw=.8);ax.set_xlabel('Duration (s)');ax.set_ylabel('RT (s)')
    axes[0,0].legend(fontsize=8)
    footer(fig,'Saved first lick at/after choice-window onset. Warm-up, negative all-lick times and invalid/negative scalar latency excluded; no trimming.\nNeutral/block/common/rare labels refer to the current trial. No raw observations enter the clustering.')
    return fig,pd.concat(records,ignore_index=True)


def rt_extension(tagged,k,out,tables,report):
    """K3 pooled-trial SD/SEM and Welch comparisons; dependence explicitly stated."""
    from itertools import combinations
    from scipy.stats import ttest_ind
    rows,tests,duration,bin_tests=[],[],[],[]
    eligible=tagged[tagged.latency_eligible]
    def pairs(g,metadata):
        result=[]
        for a,b in combinations(range(1,k+1),2):
            x=g.loc[g.cluster_label.eq(a),'latency_s'];y=g.loc[g.cluster_label.eq(b),'latency_s']
            test=ttest_ind(x,y,equal_var=False) if min(len(x),len(y))>=2 else None
            result.append(dict(**metadata,cluster_a=a,cluster_b=b,n_a=len(x),n_b=len(y),delta_s=x.mean()-y.mean(),
                               p_raw=test.pvalue if test else np.nan,t=test.statistic if test else np.nan))
        return result
    def holm(records):
        frame=pd.DataFrame(records);frame['p_holm']=np.nan
        good=frame.p_raw.dropna().sort_values();m=len(good)
        if m:frame.loc[good.index,'p_holm']=np.minimum(1,np.maximum.accumulate(good.to_numpy()*(m-np.arange(m))))
        return frame
    for name,mask in bh.rt_masks(eligible).items():
        g=eligible[mask]
        for c,x in g.groupby('cluster_label'):
            rows.append(dict(condition=name,cluster_label=c,mean=x.latency_s.mean(),sd=x.latency_s.std(),sem=x.latency_s.sem(),n_trials=len(x)))
        tests.extend(pairs(g,dict(condition=name)))
        b=bh.duration_bins(g,shared_edges=True)
        for bin_id,h in b.groupby('duration_bin'):
            bin_tests.extend(pairs(h,dict(condition=name,duration_bin=bin_id)))
            for c,x in h.groupby('cluster_label'):
                duration.append(dict(condition=name,duration_bin=bin_id,cluster_label=c,duration_s=x.duration_s.mean(),
                                     mean=x.latency_s.mean(),sem=x.latency_s.sem(),n_trials=len(x)))
    summary=pd.DataFrame(rows);dur=pd.DataFrame(duration)
    summary.to_csv(tables/'K3_rt_condition_summary.csv',index=False)
    holm(tests).to_csv(tables/'K3_rt_pairwise_tests.csv',index=False)
    holm(bin_tests).to_csv(tables/'K3_rt_binwise_pairwise_tests.csv',index=False)
    dur.to_csv(tables/'K3_rt_duration_binned_extended.csv',index=False)
    for error in ['sem','sd']:
        fig,axes=shell(f'K={k}: pooled-trial reaction time, mean +/- {error.upper()}',4,4,size=(19,17),
                       note='Pooled individual trials, matching the reference supplement. This figure uses different weighting from the core session-mean RT page.')
        for ax,name in zip(axes.flat,bh.rt_masks(eligible)):
            g=summary[summary.condition.eq(name)]
            for r in g.itertuples():
                ax.errorbar(r.cluster_label,r.mean,yerr=getattr(r,error),fmt='o',color=COLORS[int(r.cluster_label)-1],capsize=4)
                ax.annotate(f'n={r.n_trials}',(r.cluster_label,r.mean),xytext=(5,8),textcoords='offset points',fontsize=7)
            ax.set_xticks(range(1,k+1),[f'C{c}' for c in range(1,k+1)]);ax.set_title(name);ax.set_ylabel('RT (s)')
        footer(fig,'Trial-level Welch tests with Holm adjustment are exported as descriptive reference comparisons; repeated measurements are not modeled.\nSD describes trial spread. SEM assumes independent trials and should not be read as animal-level uncertainty.')
        save(fig,out/f'K3_7_reaction_time_mean_{error}',report if error=='sem' else None)
    fig,axes=shell('K=3: reaction time with shared duration bins',4,4,size=(20,19),
                   note='Shared physical-duration bin edges across clusters within condition/category. Pooled-trial mean +/- SEM; y scales vary.')
    for ax,name in zip(axes.flat,bh.rt_masks(eligible)):
        for c in range(1,k+1):
            g=dur[dur.condition.eq(name)&dur.cluster_label.eq(c)].sort_values('duration_s')
            ax.errorbar(g.duration_s,g['mean'],yerr=g['sem'],fmt='o-',color=COLORS[c-1],label=f'C{c}',ms=3)
        ax.set_title(name);ax.set_xlabel('Duration (s)');ax.set_ylabel('RT (s)')
    footer(fig,'Binwise Welch tests and Holm-adjusted p values are in K3_rt_binwise_pairwise_tests.csv. Tests treat trials as independent; exploratory only.')
    save(fig,out/'K3_7_reaction_time_shared_bins',report)
