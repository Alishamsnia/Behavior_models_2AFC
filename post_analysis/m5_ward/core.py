"""M5 contrasts in the same feature order and Ward geometry as the reference."""
from post_analysis.zero_anchored_ward.core import (
    EPSILON, FEATURES, KEYS, LABELS, SEED, clustering, distance_matrix,
    normalize, partition, ward_tree,
)

FULL = 'M5_joint_dynamic_wslsHist_action_hist'
REDUCED = (
    'M5_pure_joint_dynamic_wslsHist_action_hist',  # F: sensory removed
    'M5_joint_dynamic_wslsHist',                 # D: action removed
    'M5_joint_dynamic_action_hist',              # C: WSLS removed
    'M5_joint_wslsHist_action_hist',             # B: dynamic removed
)
MODELS = (FULL, *REDUCED)
FORMULAS = ('L(F) - L(A)', 'L(D) - L(A)', 'L(C) - L(A)', 'L(B) - L(A)')
