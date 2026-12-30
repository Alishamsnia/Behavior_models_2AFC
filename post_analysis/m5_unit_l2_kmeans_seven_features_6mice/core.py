"""Seven M5 unique-contribution gains (four mechanisms + internal bias + short and long lapse), direct row L2, K-means.

Same method as post_analysis.m5_unit_l2_kmeans_five_features_6mice (itself version3 + internal bias), with
two more coordinates:

    internal bias = L(full M5 with kappa fixed to 1) - L(full M5)
    short lapse   = L(full M5 without the short lapse, ell_short = 0) - L(full M5)
    long lapse    = L(full M5 without the long lapse, ell_long = 0) - L(full M5)

Each is the held-out NLL cost of removing that component, exactly like the four leave-one-mechanism-out
gains. All seven coordinates are nats/trial, so no column scaling: g+ = max(g, 0), z = g+ / sqrt(sum g+^2 + eps^2), sklearn K-means on z.
The K-means settings (n_init, seed) and the cluster-ordering rule are reused unchanged.
"""
from dataclasses import dataclass

import numpy as np

from post_analysis.m5_unit_l2_kmeans.core import EPSILON, KEYS, N_INIT, SEED, kmeans, order_by_sensory  # noqa: F401
from post_analysis.m5_unit_l2_kmeans import core as four

FEATURES = (*four.FEATURES, 'internal_bias', 'short_lapse', 'long_lapse')
LABELS = (*four.LABELS, 'Internal bias', 'Short lapse', 'Long lapse')
TICKS = ('Sensory', 'Action\nhistory', 'WSLS\nhistory', 'Dynamic\ncontext', 'Internal\nbias', 'Short\nlapse', 'Long\nlapse')
REPORT_K = (2, 3, 4, 5)

FULL = four.FULL
NO_INTERNAL_BIAS = 'M5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1'
NO_SHORT_LAPSE = 'M5_joint_dynamic_wslsHist_action_hist_no_short_lapse'
NO_LONG_LAPSE = 'M5_joint_dynamic_wslsHist_action_hist_no_long_lapse'
REDUCED = (*four.REDUCED, NO_INTERNAL_BIAS,   # E: internal bias removed (kappa = 1)
           NO_SHORT_LAPSE, NO_LONG_LAPSE)     # G, H: short / long lapse removed
MODELS = (FULL, *REDUCED)
FORMULAS = (*four.FORMULAS, 'L(E) - L(A)', 'L(G) - L(A)', 'L(H) - L(A)')
assert len(FEATURES) == len(LABELS) == len(TICKS) == len(REDUCED) == len(FORMULAS) == 7


@dataclass
class Geometry:
    positive: np.ndarray
    norm: np.ndarray            # L2 norm of positive gains, nats/trial
    z: np.ndarray
    eligible: np.ndarray
    theta: np.ndarray           # atan2(action+, sensory+); NaN when both are zero
    off_plane_share: np.ndarray  # squared share of WSLS + dynamic + internal bias + lapses in z


def normalize(gains, epsilon=EPSILON):
    """g+ = max(g, 0); z = g+ / sqrt(sum g+^2 + eps^2). Zero rows are unresolved (not clustered)."""
    x = np.asarray(gains, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(FEATURES) or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError(f'Expected at least two rows of {len(FEATURES)} finite signed gains')
    positive = np.maximum(x, 0.)
    norm = np.linalg.norm(positive, axis=1)
    z = positive / np.hypot(norm, epsilon)[:, None]
    planar = (positive[:, 0] > 0) | (positive[:, 1] > 0)
    theta = np.where(planar, np.arctan2(positive[:, 1], positive[:, 0]), np.nan)
    squared = np.sum(z**2, axis=1)
    off = np.divide(np.sum(z[:, 2:]**2, axis=1), squared, out=np.full(len(z), np.nan), where=squared > 0)
    return Geometry(positive, norm, z, norm > 0, theta, off)


def full_labels(geom, k):
    """K-means labels for every session (0 = unresolved); clusters ordered by mean positive sensory gain,
    as in version3. The report renumbers them by median signed sensory gain (runs._median_order)."""
    out = np.zeros(len(geom.z), dtype=int)
    z, pos = geom.z[geom.eligible], geom.positive[geom.eligible]
    labels = kmeans(z, k).labels_
    out[geom.eligible] = order_by_sensory(labels, pos, z)
    return out
