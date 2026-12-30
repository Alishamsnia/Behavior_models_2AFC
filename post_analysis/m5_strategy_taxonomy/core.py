"""M5 unique-contribution contrasts used by the strategy taxonomy."""
FEATURES = ('sensory', 'action_history_total', 'wsls_history_total', 'dynamic_context_total')
LABELS = ('Sensory', 'Action history', 'WSLS history', 'Dynamic context')
FULL = 'M5_joint_dynamic_wslsHist_action_hist'
REDUCED = (
    'M5_pure_joint_dynamic_wslsHist_action_hist',  # F: sensory removed
    'M5_joint_dynamic_wslsHist',                 # D: action removed
    'M5_joint_dynamic_action_hist',              # C: WSLS removed
    'M5_joint_wslsHist_action_hist',             # B: dynamic removed
)
MODELS = (FULL, *REDUCED)
FORMULAS = ('L(F) - L(A)', 'L(D) - L(A)', 'L(C) - L(A)', 'L(B) - L(A)')
KEYS = ['subject', 'session_id']
