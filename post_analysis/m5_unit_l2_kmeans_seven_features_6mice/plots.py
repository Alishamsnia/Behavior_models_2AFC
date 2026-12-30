"""Page 1 (fingerprint): the version3 fingerprint (m5_unit_l2_kmeans.plots.fingerprint) with seven gain columns."""
import numpy as np
import pandas as pd

from post_analysis.m5_unit_l2_kmeans.plots import COLORS, footer, matrix, means_equal_mouse, shell
from .core import FEATURES, KEYS, LABELS


def fingerprint(raw, gains, geom, ll, observed, k):
    active = ll.cluster_label.gt(0).to_numpy()
    lab = ll.cluster_label.to_numpy()
    directions = pd.DataFrame(geom.z, columns=FEATURES).assign(subject=raw.subject, cluster_label=lab).loc[active]
    obs = observed.merge(ll[KEYS+['cluster_label']], on=KEYS, validate='one_to_one')
    obs = obs[obs.cluster_label.gt(0)]
    columns = ['balanced_accuracy', 'choose_long', 'common_accuracy', 'rare_accuracy']
    a = means_equal_mouse(directions, list(FEATURES)).reindex(range(1, k+1))
    b = means_equal_mouse(obs, columns).reindex(range(1, k+1))
    fig, axes = shell(f'K={k}: cluster fingerprints', 2, 3, size=(18, 11),
                      note='Cells average session values within each mouse, then average available mice equally. '
                           'Clusters numbered by descending median sensory gain.')
    matrix(axes[0, 0], a, LABELS, [f'C{c}' for c in a.index], 'Unit-L2 gain directions', 0, 1)
    matrix(axes[0, 1], b, ['Balanced accuracy', 'P(long)', 'Common accuracy', 'Rare accuracy'], [f'C{c}' for c in b.index],
           'Observed behavior (descriptive)', 0, 1)
    counts = pd.crosstab(ll.cluster_label, ll.subject).reindex(range(1, k+1), fill_value=0)
    matrix(axes[0, 2], counts, counts.columns, [f'C{c}' for c in counts.index], 'Mouse/session support', 0, None, 'Blues', '.0f')
    signed = pd.DataFrame(gains, columns=FEATURES).assign(subject=raw.subject, cluster_label=lab).loc[active]
    raw_means = means_equal_mouse(signed, list(FEATURES)).reindex(range(1, k+1))
    lim = max(float(np.nanmax(np.abs(raw_means))), 1e-12)
    matrix(axes[1, 0], raw_means, LABELS, [f'C{c}' for c in raw_means.index],
           'Original signed gains (nats/trial)', -lim, lim, 'RdBu_r', '.3f')
    effects = ['block_context_shift', 'rare_accuracy_cost', 'adjusted_rapid_S2L_recovery', 'adjusted_rapid_L2S_recovery']
    em = means_equal_mouse(obs, effects).reindex(range(1, k+1))*100
    matrix(axes[1, 1], em, ['Context shift', 'Common-rare gap', 'S2L recovery', 'L2S recovery'],
           [f'C{c}' for c in em.index], 'Observed effects (percentage points)', -30, 30, 'RdBu_r', '.1f')
    norms = pd.DataFrame(dict(subject=raw.subject, cluster_label=lab, norm=geom.norm)).loc[active]
    nm = means_equal_mouse(norms, ['norm']).reindex(range(1, k+1))
    axes[1, 2].bar(range(1, k+1), nm.norm, color=COLORS[:k])
    axes[1, 2].set_xticks(range(1, k+1), [f'C{c}' for c in range(1, k+1)])
    axes[1, 2].set_title('Pre-L2 magnitude (equal-mouse mean)')
    axes[1, 2].set_ylabel('Norm of positive gains (nats/trial)')
    footer(fig, 'Groups describe relative predictive gains (nats/trial directions). They are not estimates of strategy-use probabilities.\n'
                'Behavior is measured in the same held-out sessions and is not independent validation.')
    return fig
