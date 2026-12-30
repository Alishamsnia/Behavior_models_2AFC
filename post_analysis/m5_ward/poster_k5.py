"""Poster layouts for K5 pages 3, 4, 6 and 7, using published data only."""
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from . import plots


def gains_page(raw, gains, labels, k=5):
    fig, axes = plt.subplots(2, 2, figsize=(15, 15))
    fig.subplots_adjust(left=.10, right=.96, bottom=.12, top=.85, hspace=.38, wspace=.30)
    rng = np.random.default_rng(11)
    for j, ax in enumerate(axes.flat):
        for c in range(1, k+1):
            for mouse, marker in plots.MOUSE_MARKERS.items():
                ix = np.flatnonzero(labels.cluster_label.eq(c) & raw.subject.eq(mouse))
                ax.scatter(c+rng.uniform(-.15,.15,len(ix)), gains[ix,j], marker=marker,
                           color=plots.COLORS[c-1], s=38, alpha=1.0, edgecolors='white', linewidths=.4)
            median = np.median(gains[labels.cluster_label.eq(c),j])
            ax.plot([c-.23,c+.23], [median]*2, color='#263238', lw=2.5)
        ax.axhline(0, color='#8a969e', ls=':', lw=1)
        ax.set_xticks(range(1,k+1), [f'C{c}' for c in range(1,k+1)])
        ax.set_title(plots.LABELS[j], loc='left', fontsize=17, pad=15, weight='bold')
        ax.set_ylabel('Signed gain (nats/trial)', fontsize=13)
        ax.tick_params(labelsize=12)
        ax.set_box_aspect(1)
    handles = [plt.Line2D([],[],marker=m,ls='',color='#52616b',label=s,ms=8) for s,m in plots.MOUSE_MARKERS.items()]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.96,.925), ncol=len(plots.MOUSE_MARKERS), frameon=False, fontsize=12)
    fig.text(.10,.965,f'Predictive gains across {k} clusters',fontsize=25,weight='bold',color='#1f303c')
    fig.text(.10,.925,'Each point is one held-out session; dark bars show cluster medians.',fontsize=13,color='#52616b')
    fig.text(.10,.045,'Negative gain indicates worse held-out prediction. Signed gains are shown before clamping and normalization.\nWard clustering uses positive gains, global column SD scaling, and row L2 normalization.',fontsize=11,color='#52616b')
    return fig


def heatmap_page(raw, gains, geom, labels, tree, k=5):
    from scipy.cluster.hierarchy import leaves_list
    active = np.flatnonzero(geom.eligible)
    order = active[leaves_list(tree)]
    order = np.array(sorted(order,key=lambda i:labels.cluster_label.iloc[i]))
    lab = labels.cluster_label.iloc[order].to_numpy()
    mouse_names = list(plots.MOUSE_MARKERS)
    mouse_colors = ['#52677e','#bf8f66','#819c91','#9a82ac']
    mice = raw.subject.iloc[order].map({s:i for i,s in enumerate(mouse_names)}).to_numpy()
    fig = plt.figure(figsize=(17,15), facecolor='white')
    gs = fig.add_gridspec(1,4,left=.14,right=.95,bottom=.20,top=.80,width_ratios=[.19,4,4,.30],wspace=.18)
    axes = [fig.add_subplot(gs[0,i]) for i in range(4)]
    n = len(order)
    axes[0].imshow((lab-1)[:,None], aspect='auto',interpolation='nearest',cmap=ListedColormap(plots.COLORS[:k]),vmin=0,vmax=k-1)
    limit = np.max(np.abs(gains))
    im1 = axes[1].imshow(gains[order],aspect='auto',interpolation='nearest',cmap='RdBu_r',vmin=-limit,vmax=limit)
    im2 = axes[2].imshow(geom.z[order],aspect='auto',interpolation='nearest',cmap='viridis',vmin=0,vmax=1)
    axes[3].imshow(mice[:,None],aspect='auto',interpolation='nearest',cmap=ListedColormap(mouse_colors),vmin=0,vmax=len(mouse_names)-1)
    feature_names = ['Sensory','Action\nhistory','WSLS\nhistory','Dynamic\ncontext']
    for ax,title in [(axes[1],'Signed predictive gain'),(axes[2],'Normalized gain profile')]:
        ax.set_xticks(range(4), feature_names, fontsize=13)
        ax.tick_params(axis='x',length=0,pad=12)
        ax.set_title(title,loc='left',fontsize=18,weight='bold',pad=20,color='#1f303c')
    for ax in axes:
        ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.set_ylim(n-.5,-.5)
    for ax in [axes[0],axes[3]]: ax.set_xticks([])
    axes[3].set_title('Mouse',fontsize=12,pad=20)
    for c in range(1,k+1):
        ix = np.flatnonzero(lab==c); mid=(ix[0]+ix[-1])/2
        axes[0].text(-1.1,mid,f'C{c}\nn = {len(ix)}',ha='right',va='center',fontsize=14,
                     color=plots.COLORS[c-1],weight='bold',clip_on=False)
    for y in np.flatnonzero(lab[1:]!=lab[:-1])+.5:
        for ax in axes: ax.axhline(y,color='white',lw=3)
    for ax,im,title,ticks in [(axes[1],im1,'Signed gain (nats/trial)',[-limit,0,limit]),
                              (axes[2],im2,'Scaled direction (unitless)',[0,.5,1])]:
        box=ax.get_position(); cax=fig.add_axes([box.x0,.105,box.width,.015])
        cb=fig.colorbar(im,cax=cax,orientation='horizontal',ticks=ticks)
        cb.outline.set_visible(False);cb.ax.tick_params(labelsize=11,length=0,pad=5)
        cb.set_label(title,fontsize=12,labelpad=7)
    fig.text(.14,.945,f'{k} clusters of predictive gain profiles',fontsize=28,weight='bold',color='#1f303c')
    fig.text(.14,.905,f'{n} held-out sessions  |  Four model contrasts  |  Zero-anchored Ward clustering',fontsize=15,color='#52616b')
    fig.legend(handles=[Patch(facecolor=color,label=name) for color,name in zip(mouse_colors,mouse_names)],
               loc='upper right',bbox_to_anchor=(.95,.88),frameon=False,ncol=len(plots.MOUSE_MARKERS),fontsize=12)
    fig.text(.14,.045,'One row per session; identical row order across panels. White lines separate clusters.\nWithin each cluster, rows follow Ward leaf order. The normalized panel discards gain magnitude; zero denotes no retained positive gain.',fontsize=11,color='#52616b')
    return fig


