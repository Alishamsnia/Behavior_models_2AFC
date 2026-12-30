"""Constants for the joint-model history-composition analysis."""
# Refit leave-one-out contrasts (used only by the data loader and comparison pages).
REFIT_FEATURES = ('sensory', 'action_history_total', 'wsls_history_total', 'dynamic_context_total')
# Joint-model (frozen) contribution scores shown on the report pages.
FEATURES = ('shapley_action', 'shapley_wsls', 'shapley_dynamic', 'history_total')
LABELS = ('Action history', 'WSLS / feedback', 'Dynamic context', 'Total history')
COMPONENTS = ('action', 'wsls', 'dynamic')
FULL = 'M5_joint_dynamic_wslsHist_action_hist'
REDUCED = (
    'M5_pure_joint_dynamic_wslsHist_action_hist',  # F: sensory removed
    'M5_joint_dynamic_wslsHist',                 # D: action removed
    'M5_joint_dynamic_action_hist',              # C: WSLS removed
    'M5_joint_wslsHist_action_hist',             # B: dynamic removed
)
MODELS = (FULL, *REDUCED)
FORMULAS = ('Shapley(action)', 'Shapley(WSLS)', 'Shapley(dynamic)', 'NLL(no history) - NLL(full)')
KEYS = ['subject', 'session_id']
