"""Fitted-parameter pages for the 22 models x 6 mice of the 6-mouse pooled Figure 25.

Same pages, panels, derived rows, masking and co-variation section as
pooled_parameter_pages.py (the 20-model, 4-mouse version, whose outputs are left
untouched). This driver only:

* uses the model registry of extra_tools/fig25_pooled_6mice.py (22 models, same
  order and labels): adds Pure_bias, M0 kappa = 1, WSLS two learning rates and
  the full M5 joint model with kappa = 1; drops the two M2 dynamic single-trial
  bias models;
* adds the subjects MC16 (66 windows) and MC17 (10 windows), with two more
  Okabe-Ito colours and their own markers;
* reads the new models' parameters:
    - Pure_bias_v1: (ell_short, ell_long, kappa) from the multistart winner;
    - Extended_WSLS_two_rates_v1: (ell_short, ell_long, a_win, a_loss); the two
      logits are shown on their rate scale, alpha_win = sigmoid(a_win) and
      alpha_loss = sigmoid(a_loss) (the package's own decode);
    - M0 kappa = 1 and M5 full kappa = 1: kappa is stored but fixed, so it is
      checked to equal 1 and then left out (it is not a fitted parameter).

Outputs (pooled/parameters/, new names):
  model_parameters_6mice_22models.pdf
  model_parameters_6mice_22models_windows.csv
  model_parameters_6mice_22models_pair_correlations.csv

No model is refitted.

  python post_analysis/expanded_model_comparison/pooled_parameter_pages_6mice.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "extra_tools"))

import numpy as np  # noqa: E402

import fig25_pooled_6mice as fig6  # noqa: E402
from post_analysis.expanded_model_comparison import parameter_covariation as covariation  # noqa: E402
from post_analysis.expanded_model_comparison import pooled_parameter_pages as base  # noqa: E402

TAG = "6mice_22models"
KAPPA_FIXED_MODELS = {"m0_sensory_kappa_fixed_1", "m5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1"}
RATE_LOGITS = {"a_win": "alpha_win", "a_loss": "alpha_loss"}  # two-rate WSLS: shown as sigmoid(logit)

EXTRA_PARAMETER_NAMES = {
    "pure_bias": ("ell_short", "ell_long", "kappa"),
    "extended_wsls_two_rates": ("ell_short", "ell_long", "a_win", "a_loss"),
    # the stored vector keeps the fixed kappa = 1 as its fifth entry
    "m0_sensory_kappa_fixed_1": ("w", "s0", "ell_short", "ell_long", "kappa"),
}
EXTRA_M5_PACKAGES = {
    "m5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1":
        ("m5_joint_history_v1", ("weight_action", "weight_wsls"), "weight_dynamic"),
}
EXTRA_STYLE = {  # Okabe-Ito orange and sky blue, distinct markers
    "MC16": dict(color="#E69F00", marker="v"),
    "MC17": dict(color="#56B4E9", marker="P"),
}
EXTRA_DESCRIPTION = {
    "alpha_win": "alpha_win = sigmoid(a_win)  (WSLS rate after a win)",
    "alpha_loss": "alpha_loss = sigmoid(a_loss)  (WSLS rate after a loss)",
}

_standard_values = base._standard_values
_m5_values = base._m5_values


def _drop_fixed_kappa(model_id: str, values: dict, where) -> dict:
    if model_id in KAPPA_FIXED_MODELS:
        kappa = values.pop("kappa")
        if not np.isclose(kappa, 1.0, rtol=0, atol=1e-12):
            raise ValueError(f"{where}: {model_id} has kappa {kappa}, expected the fixed value 1")
    return values


def standard_values(model_id, window_dir):
    values = _standard_values(model_id, window_dir)
    values = {RATE_LOGITS.get(name, name): (float(base._sigmoid(v)) if name in RATE_LOGITS else v)
              for name, v in values.items()}
    return _drop_fixed_kappa(model_id, values, window_dir)


def m5_values(model_id, window_dir):
    return _drop_fixed_kappa(model_id, _m5_values(model_id, window_dir), window_dir)


def configure() -> None:
    """Point the 20-model module (and its co-variation section) at the 6-mouse, 22-model registry."""
    base.fig25 = SimpleNamespace(MODEL_SPECS=fig6.MODEL_SPECS, EXPECTED_WINDOWS=fig6.EXPECTED_WINDOWS,
                                 MICE=fig6.MICE)
    base.MICE = fig6.MICE
    base.STYLE = {**base.STYLE, **EXTRA_STYLE}
    base.EXTRA_PARAMETER_NAMES = {**base.EXTRA_PARAMETER_NAMES, **EXTRA_PARAMETER_NAMES}
    base.M5_PACKAGES = {**base.M5_PACKAGES, **EXTRA_M5_PACKAGES}
    base.DESCRIPTION.update(EXTRA_DESCRIPTION)
    base._standard_values = standard_values
    base._m5_values = m5_values
    # 6 subject columns + pooled in the co-variation section (4 + pooled at 15 in)
    base.PAGE_WIDTH = 20
    base.PDF_NAME = f"model_parameters_{TAG}.pdf"
    base.CSV_NAME = f"model_parameters_{TAG}_windows.csv"
    base.PAIRS_CSV_NAME = f"model_parameters_{TAG}_pair_correlations.csv"
    covariation.PAIRS_CSV_NAME = base.PAIRS_CSV_NAME
    missing = set(fig6.MICE) - set(base.STYLE)
    if missing:
        raise RuntimeError(f"no plot style for {sorted(missing)}")


def main() -> None:
    configure()
    base.main()


if __name__ == "__main__":
    main()
