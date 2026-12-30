"""Lapse-removed variants of the full M5 joint model (sensory + action + WSLS + dynamic).

One package, three models, selected by ``lapse_mode``:

* ``none``     -- both category lapses removed:  p_t = q_t
* ``no_short`` -- short-category lapse removed:  p_t = q_t on short trials
* ``no_long``  -- long-category lapse removed:   p_t = q_t on long trials

Everything else (histories, Bayesian readout, mixture weights, free kappa,
fitting blocks and budgets, donor initialization) is the unchanged full M5
model, imported read-only from ``src/m5_joint_history_v1``. No existing
model, runner, registry or config is modified by this package.

Two deliberate differences from the full model:

1. Initialization uses the same four saved donor fits, with only the removed
   lapse(s) dropped (projected to zero).
2. There are no protected references and no "M5 <= best donor" guarantee:
   a lapse-removed corner does not reproduce its lapse-fitted donor, so the
   returned checkpoint is the best eligible point of the joint run itself.
"""

BASE_MODEL_ID = "M5_joint_dynamic_wslsHist_action_hist"
MODEL_IDS = {
    "none": BASE_MODEL_ID + "_no_lapse",
    "no_short": BASE_MODEL_ID + "_no_short_lapse",
    "no_long": BASE_MODEL_ID + "_no_long_lapse",
}
SCHEMA_VERSION = "m5_joint_no_lapse_v1"
