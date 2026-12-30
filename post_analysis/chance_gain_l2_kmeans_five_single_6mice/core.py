"""Five standalone single models, gain over chance, direct row L2, K-means.

Same normalization, K-means settings and cluster ordering as the version3 unit-L2 run and the
five-feature six-mouse run; only the gains differ. Each coordinate is one single model fitted alone:

    g_k = ln 2 - L(single model k)

ln 2 is the held-out loss of a random (p = 0.5) choice, so g_k is the nats/trial that model k alone
gains over chance. All five coordinates are nats/trial, so no column scaling:
g+ = max(g, 0), z = g+ / sqrt(sum g+^2 + eps^2), sklearn K-means on z.
"""
import numpy as np

from post_analysis.m5_unit_l2_kmeans_five_features_6mice.core import (  # noqa: F401
    EPSILON, FEATURES, KEYS, LABELS, N_INIT, REPORT_K, SEED, TICKS, Geometry, full_labels, normalize)

LN2 = float(np.log(2))
# Feature order as the five-feature run: sensory, action history, WSLS history, dynamic context, internal bias.
MODELS = ('M0_sensory_v1_kappa_fixed_1',      # sensory_noInternalBias_lapse
          'Extended_action_v1',               # actionHistory_lapse
          'Extended_WSLS_v1',                 # wslsHistory_lapse
          'Pure_dynamic_block_length_v1',     # learnRatio_learnDynamicBlockSwitch_lapse
          'Pure_bias_v1')                     # internalBias_lapse
SHORT = ('sensory_noInternalBias_lapse', 'actionHistory_lapse', 'wslsHistory_lapse',
         'learnRatio_learnDynamicBlockSwitch_lapse', 'internalBias_lapse')
FORMULAS = tuple(f'ln 2 - L({s})' for s in SHORT)
assert len(FEATURES) == len(MODELS) == len(SHORT) == 5
