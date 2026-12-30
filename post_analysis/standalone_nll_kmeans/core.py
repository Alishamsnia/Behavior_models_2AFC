"""Standalone-model NLL geometry: per-session exp(-L) shares (L1), K-means.

Input per held-out session: mean test NLL (nats/trial) of four standalone models,
each the only mechanism predicting choice, on the trials evaluated by all four:
M0 sensory, Extended action history, Extended WSLS history, Pure dynamic context.
No gains and no reference model. Per session only (no column scaling, no mean
subtraction): q_k = exp(-L_k), the geometric-mean probability given to the observed
choices (higher = better), then w_k = q_k / sum_j q_j. K-means runs on w.
Clusters are numbered by descending mean sensory share.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from scipy.spatial.distance import pdist, squareform

FEATURES = ('sensory', 'action_history', 'wsls_history', 'dynamic_context')
LABELS = ('Sensory', 'Action history', 'WSLS history', 'Dynamic context')
SEED = 20261104
N_INIT = 50
KEYS = ['subject', 'session_id']
REPORT_K = (2, 3, 4, 5)
DIAGNOSTIC_K = tuple(range(2, 9))
DEFAULT_K = 3

# The four standalone models whose NLLs are the clustering input (order = FEATURES).
STANDALONE = (
    'M0_sensory_v1',                  # sensory evidence + lapse
    'Extended_action_v1',             # action history only + lapse
    'Extended_WSLS_v1',               # WSLS history only + lapse
    'Pure_dynamic_block_length_v1',   # dynamic block context only + lapse
)
MODELS = STANDALONE
FORMULAS = tuple(f'L({m})' for m in STANDALONE)

# The M5 family is loaded only for the shared behavior timeline, descriptive parameter
# annotations and the check that sessions/trials match the other clustering runs.
M5_FULL = 'M5_joint_dynamic_wslsHist_action_hist'
M5_REDUCED = (
    'M5_pure_joint_dynamic_wslsHist_action_hist',
    'M5_joint_dynamic_wslsHist',
    'M5_joint_dynamic_action_hist',
    'M5_joint_wslsHist_action_hist',
)
M5_MODELS = (M5_FULL, *M5_REDUCED)
M5_FEATURES = ('sensory', 'action_history_total', 'wsls_history_total', 'dynamic_context_total')
ANNOTATION_MODELS = (*STANDALONE, *M5_MODELS)


@dataclass
class Geometry:
    nll: np.ndarray        # raw mean NLL per model (nats/trial); lower = better
    positive: np.ndarray   # q = exp(-L): geometric-mean probability of the observed choices
    scale: np.ndarray      # all ones: no column scaling (kept for shared table code)
    scaled: np.ndarray     # identical to q
    norm: np.ndarray       # sum_k q_k: the per-session total divided out (display only)
    z: np.ndarray          # clustering input: w = q / sum q (sums to 1 per session)
    eligible: np.ndarray   # every finite session is clustered
    theta: np.ndarray      # atan2(w_action, w_sensory)
    off_plane_share: np.ndarray  # (w_wsls^2 + w_dynamic^2) / |w|^2


def normalize(nll):
    """Per-session only: q = exp(-L), w = q / sum(q). No column statistics are used."""
    x = np.asarray(nll, dtype=float)
    if x.ndim != 2 or x.shape[1] != 4 or len(x) < 2 or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError('Expected at least two rows of four finite, non-negative mean NLLs')
    q = np.exp(-x)
    total = q.sum(axis=1)
    z = q / total[:, None]
    theta = np.arctan2(z[:, 1], z[:, 0])
    off = (z[:, 2]**2 + z[:, 3]**2) / np.sum(z**2, axis=1)
    return Geometry(x.copy(), q, np.ones(4), q.copy(), total, z, np.ones(len(x), dtype=bool), theta, off)


def order_by_sensory(labels, positive, z):
    """Cluster 1 = highest mean sensory share w; ties by mean sensory q, then first member."""
    groups = np.unique(labels)
    key = lambda c: (-z[labels == c, 0].mean(), -positive[labels == c, 0].mean(), np.flatnonzero(labels == c)[0])
    mapping = {c: i+1 for i, c in enumerate(sorted(groups, key=key))}
    return np.array([mapping[c] for c in labels], dtype=int)


def kmeans(z, k, seed=SEED, n_init=N_INIT):
    model = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(z)
    if len(np.unique(model.labels_)) != k:
        raise ValueError(f'K-means returned fewer than {k} non-empty clusters')
    return model


def spherical_kmeans(z, k, seed=SEED, n_init=N_INIT, iterations=300):
    """True spherical K-means (sensitivity only): rows are rescaled to unit L2 first."""
    z = z / np.linalg.norm(z, axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    best, best_score = None, -np.inf
    for _ in range(n_init):
        centers = z[rng.choice(len(z), k, replace=False)]
        labels = None
        for _ in range(iterations):
            new = np.argmax(z @ centers.T, axis=1)
            if labels is not None and np.array_equal(new, labels):
                break
            labels = new
            for c in range(k):
                members = z[labels == c]
                if len(members) == 0:  # reseed an empty cluster with the worst-fit session
                    worst = np.argmin(np.max(z @ centers.T, axis=1))
                    centers[c] = z[worst]
                    continue
                s = members.sum(axis=0)
                centers[c] = s / np.linalg.norm(s)
        score = np.sum(np.max(z @ centers.T, axis=1))
        if len(np.unique(labels)) == k and score > best_score:
            best, best_score = labels.copy(), score
    if best is None:
        raise ValueError('Spherical K-means could not find K non-empty clusters')
    return best


def partition(z, k, positive):
    """Ordered K-means labels for active rows (z, positive restricted to eligible sessions)."""
    return order_by_sensory(kmeans(z, k).labels_, positive, z)


def full_labels(geom, k):
    out = np.zeros(len(geom.z), dtype=int)
    out[geom.eligible] = partition(geom.z[geom.eligible], k, geom.positive[geom.eligible])
    return out


def clustering(nll, subjects, replicates=100, k_values=DIAGNOSTIC_K):
    """Descriptive K diagnostics. K3 is the predefined reporting target."""
    g = normalize(nll)
    ix = np.flatnonzero(g.eligible)
    x, sub = np.asarray(nll)[ix], np.asarray(subjects)[ix]
    z, pos = g.z[ix], g.positive[ix]
    distinct = np.unique(z, axis=0).shape[0]
    ks = [k for k in k_values if k < len(z) and k <= distinct]
    models = {k: kmeans(z, k) for k in ks}
    labels = {k: order_by_sensory(models[k].labels_, pos, z) for k in ks}
    rng = np.random.default_rng(SEED)
    stability = {k: [] for k in ks}
    draws = []
    for b in range(replicates):
        take = np.sort(rng.choice(len(x), max(3, int(.8*len(x))), replace=False))
        zs = normalize(x[take]).z
        for k in ks:
            try:
                lab = kmeans(zs, k, seed=SEED+b+1).labels_
            except ValueError as exc:
                draws.append(dict(replicate=b, K=k, ari=np.nan, n_sessions=len(take), status=str(exc)))
                continue
            score = adjusted_rand_score(labels[k][take], lab)
            stability[k].append(score)
            draws.append(dict(replicate=b, K=k, ari=score, n_sessions=len(take), status='ok'))
    rows, loo, init = [], [], []
    for k, lab in labels.items():
        counts = pd.crosstab(pd.Series(sub, name='subject'), pd.Series(lab, name='cluster')).reindex(
            index=np.unique(sub), columns=range(1, k+1), fill_value=0)
        a = np.asarray(stability[k])
        seeds = [adjusted_rand_score(lab, kmeans(z, k, seed=SEED+1000+s).labels_) for s in range(20)]
        init.extend(dict(K=k, seed=SEED+1000+s, ari_to_primary=v) for s, v in enumerate(seeds))
        sph = spherical_kmeans(z, k)
        rows.append(dict(K=k, silhouette=silhouette_score(z, lab, metric='euclidean'),
                         silhouette_cosine=silhouette_score(z, lab, metric='cosine'),
                         davies_bouldin=davies_bouldin_score(z, lab),
                         calinski_harabasz=calinski_harabasz_score(z, lab),
                         inertia=models[k].inertia_,
                         stability_ari_median=np.median(a) if len(a) else np.nan,
                         stability_ari_q10=np.quantile(a, .1) if len(a) else np.nan,
                         stability_ari_q90=np.quantile(a, .9) if len(a) else np.nan,
                         stability_valid_replicates=len(a),
                         seed_ari_min=min(seeds),
                         spherical_kmeans_ari=adjusted_rand_score(lab, sph),
                         min_mouse_cluster_count=int(counts.to_numpy().min()),
                         all_mice_in_every_cluster=bool(counts.to_numpy().min() > 0),
                         sizes='/'.join(str(np.sum(lab == c)) for c in range(1, k+1)),
                         mean_sensory_share='/'.join(f'{z[lab == c, 0].mean():.4f}' for c in range(1, k+1))))
        for mouse in np.unique(sub):
            take = np.flatnonzero(sub != mouse)
            try:
                ar = adjusted_rand_score(lab[take], kmeans(normalize(x[take]).z, k).labels_)
                loo.append(dict(K=k, omitted_mouse=mouse, ari=ar, n_sessions=len(take), status='ok'))
            except ValueError as exc:
                loo.append(dict(K=k, omitted_mouse=mouse, ari=np.nan, n_sessions=len(take), status=str(exc)))
    table = pd.DataFrame(rows).sort_values('K').reset_index(drop=True)
    best = int(table.loc[table.silhouette.idxmax(), 'K'])
    table['best_silhouette'] = table.K.eq(best)
    table['default_target'] = table.K.eq(DEFAULT_K)
    full = {}
    for k, lab in labels.items():
        full[k] = np.zeros(len(nll), dtype=int)
        full[k][ix] = lab
    return g, full, table, pd.DataFrame(draws), pd.DataFrame(loo), pd.DataFrame(init), best


def distance_matrix(z):
    return squareform(pdist(z, metric='euclidean'))
