"""Poster layouts for K3/K4/K5 pages 3 and 4 (standalone-NLL share K-means)."""
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from . import core, plots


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
        ax.axhline(np.log(2), color='#8a969e', ls=':', lw=1)
        ax.set_xticks(range(1,k+1), [f'C{c}' for c in range(1,k+1)])
        ax.set_title(plots.LABELS[j], loc='left', fontsize=17, pad=15, weight='bold')
        ax.set_ylabel('Held-out NLL (nats/trial)', fontsize=13)
        ax.tick_params(labelsize=12)
        ax.set_box_aspect(1)
    handles = [plt.Line2D([],[],marker=m,ls='',color='#52616b',label=s,ms=8) for s,m in plots.MOUSE_MARKERS.items()]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.96,.925), ncol=len(plots.MOUSE_MARKERS), frameon=False, fontsize=12)
    fig.text(.10,.965,f'Standalone-model NLL across {k} clusters',fontsize=25,weight='bold',color='#1f303c')
    fig.text(.10,.925,'Each point is one held-out session; dark bars show cluster medians.',fontsize=13,color='#52616b')
    fig.text(.10,.045,'Lower NLL = better held-out prediction; dotted line = ln 2 (chance). Raw NLLs are shown before normalization.\nK-means uses the per-session shares w = exp(-L) / sum exp(-L).',fontsize=11,color='#52616b')
    return fig


def heatmap_page(raw, gains, geom, labels, k=5):
    order = plots.heatmap_order(geom, labels)
    lab = labels.cluster_label.iloc[order].to_numpy()
    mouse_names = list(plots.MOUSE_MARKERS)
    mouse_colors = ['#52677e','#bf8f66','#819c91','#9a82ac']
    mice = raw.subject.iloc[order].map({s:i for i,s in enumerate(mouse_names)}).to_numpy()
    fig = plt.figure(figsize=(17,15), facecolor='white')
    gs = fig.add_gridspec(1,4,left=.14,right=.95,bottom=.20,top=.80,width_ratios=[.19,4,4,.30],wspace=.18)
    axes = [fig.add_subplot(gs[0,i]) for i in range(4)]
    n = len(order)
    axes[0].imshow((lab-1)[:,None], aspect='auto',interpolation='nearest',cmap=ListedColormap(plots.COLORS[:k]),vmin=0,vmax=k-1)
    lo, hi = float(gains.min()), float(gains.max())
    im1 = axes[1].imshow(gains[order],aspect='auto',interpolation='nearest',cmap='viridis_r',vmin=lo,vmax=hi)
    zlo, zhi = float(geom.z.min()), float(geom.z.max())
    im2 = axes[2].imshow(geom.z[order],aspect='auto',interpolation='nearest',cmap='viridis',vmin=zlo,vmax=zhi)
    axes[3].imshow(mice[:,None],aspect='auto',interpolation='nearest',cmap=ListedColormap(mouse_colors),vmin=0,vmax=len(mouse_names)-1)
    feature_names = ['Sensory','Action\nhistory','WSLS\nhistory','Dynamic\ncontext']
    for ax,title in [(axes[1],'Held-out NLL'),(axes[2],'Share of exp(-NLL) (K-means input)')]:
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
    for ax,im,title,ticks in [(axes[1],im1,'Mean NLL L (nats/trial); lower = better',[lo,(lo+hi)/2,hi]),
                              (axes[2],im2,'Share w = exp(-L) / sum exp(-L)',[zlo,(zlo+zhi)/2,zhi])]:
        box=ax.get_position(); cax=fig.add_axes([box.x0,.105,box.width,.015])
        cb=fig.colorbar(im,cax=cax,orientation='horizontal',ticks=ticks)
        cb.outline.set_visible(False);cb.ax.tick_params(labelsize=11,length=0,pad=5)
        cb.ax.set_xticklabels([f'{t:.3f}' for t in ticks]);[lab.set_ha(side) for lab,side in zip(cb.ax.get_xticklabels(),('left','center','right'))];cb.set_label(title,fontsize=12,labelpad=7)
    fig.text(.14,.945,f'{k} clusters of standalone-model fit profiles',fontsize=28,weight='bold',color='#1f303c')
    fig.text(.14,.905,f'{n} held-out sessions  |  Four standalone models  |  K-means on per-session exp(-NLL) shares',fontsize=15,color='#52616b')
    fig.legend(handles=[Patch(facecolor=color,label=name) for color,name in zip(mouse_colors,mouse_names)],
               loc='upper right',bbox_to_anchor=(.95,.88),frameon=False,ncol=len(plots.MOUSE_MARKERS),fontsize=12)
    fig.text(.14,.045,'One row per session; identical row order across panels. White lines separate clusters.\nWithin each cluster, rows follow the sensory-to-action share angle theta. The right panel is the clustering input; each row sums to 1.',fontsize=11,color='#52616b')
    if k == 5:
        add_loss_panel(fig, axes, raw, order, lab)
        axes[1].set_title('Held-out NLL, L', loc='left', fontsize=18, weight='bold', pad=20, color='#1f303c')
        axes[2].set_title('Share (K-means input), w', loc='left', fontsize=18, weight='bold', pad=20, color='#1f303c')
    return fig


LOSS_NAMES = ['Sensory', 'Action\nhistory', 'WSLS\nhistory', 'Dynamic\ncontext']


def add_loss_panel(fig, axes, raw, order, lab):
    """K5 only: insert q = exp(-L) left of L; the other panels keep their size in inches."""
    losses = raw[[f'nll__{m}' for m in core.STANDALONE]].to_numpy()
    np.testing.assert_allclose(raw[list(core.FEATURES)].to_numpy(), losses, atol=1e-12, rtol=0)
    q = np.exp(-losses)
    old, height = fig.get_size_inches()
    gain = axes[1].get_position()
    gap = (axes[2].get_position().x0-gain.x1)*old
    width = gain.width*old*5/4
    shift, new = width+gap, old+width+gap
    anchor = axes[0].get_position().x0
    for ax in list(fig.axes):
        box = ax.get_position()
        moved = box.x0*old + (shift if ax is not axes[0] else 0)
        ax.set_position([moved/new, box.y0, box.width*old/new, box.height])
    for text in fig.texts:
        text.set_x(text.get_position()[0]*old/new)
    fig.set_size_inches(new, height)
    fig.legends[0].set_bbox_to_anchor(((.95*old+shift)/new, .88), transform=fig.transFigure)
    x0 = gain.x0*old/new
    ax = fig.add_axes([x0, gain.y0, width/new, gain.height])
    im = ax.imshow(q[order], aspect='auto', interpolation='nearest', cmap='viridis', vmin=q.min(), vmax=q.max())
    ax.set_xticks(range(4), LOSS_NAMES, fontsize=13)
    ax.tick_params(axis='x', length=0, pad=12)
    ax.set_yticks([])
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.set_ylim(len(order)-.5, -.5)
    ax.set_title('Per-trial likelihood, q = exp(-L)', loc='left', fontsize=18, weight='bold', pad=20, color='#1f303c')
    for y in np.flatnonzero(lab[1:] != lab[:-1])+.5: ax.axhline(y, color='white', lw=3)
    cax = fig.add_axes([x0, .105, width/new, .015])
    ticks = [q.min(), .5, q.max()] if q.min() < .5 < q.max() else [q.min(), (q.min()+q.max())/2, q.max()]
    cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=ticks)
    cb.ax.set_xticklabels([f'{t:.3f}' if t != .5 else '0.5 (chance)' for t in ticks])
    for label, side in zip(cb.ax.get_xticklabels(), ['left', 'center', 'right']): label.set_ha(side)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=11, length=0, pad=5)
    cb.set_label('Geometric-mean P(observed choice); higher = better', fontsize=12, labelpad=7)
    fig.text(anchor*old/new, .018, 'q = exp(-L) per model;  w = q / (q_sensory + q_action + q_WSLS + q_dynamic) within each session.  '
             'All four NLLs use the same held-out trials (evaluated by all four standalone models).',
             fontsize=11, color='#52616b')
