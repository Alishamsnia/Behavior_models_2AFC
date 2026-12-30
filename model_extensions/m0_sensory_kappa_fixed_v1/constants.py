"""Identity of the fixed-kappa sensory model (no imports, safe everywhere)."""

BASE_MODEL_ID = "M0_sensory_v1"
MODEL_ID = "M0_sensory_v1_kappa_fixed_1"
SCHEMA_VERSION = "m0_kappa_fixed_1_overlay_v1"
KAPPA_MODE = "fixed_one"
FIXED_KAPPA = 1.0
# Raw coordinate order is M0's (w, s0, ell_short, ell_long, log kappa).
KAPPA_INDEX = 4
PARAMETER_ORDER = ("w", "s0", "ell_short", "ell_long", "kappa")
FREE_PARAMETER_ORDER = ("w", "s0", "ell_short", "ell_long")
