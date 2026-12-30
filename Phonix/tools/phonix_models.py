"""The Phonix model list: the user's 16 models (+ the M0 donor the M5 joints need).

Every entry runs an existing, unchanged runner from scripts/.  Flags reproduce
the local launchers exactly (scripts/_mc16_mc17_launch.sh, run_pure_bias.sh,
run_m0_sensory_kappa_fixed_1.sh, run_m5_no_lapse_queue.sh):

* stage 1 (independent fits):  --workflow full_session_matched (except
  M1_action_kernel, launched without it), --optimizer lbfgs, --sliding-only,
  --resume; M0-type runners use --parallel-workers/--cpu-threads-per-worker,
  the others --rolling-workers/--rolling-threads-per-worker.
* stage 2 (M5 joints): one process per window, --window-id W --threads 1
  --resume, reading the stage-1 source fits from --source-results-dir.  Source
  windows without a converged winner must be forced (locally, with
  extra_tools/forced_best_train_nll.py) before stage 2.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    key: str
    number: int | None        # the user's numbering (None = required donor)
    label: str
    model_id: str             # results folder name
    stem: str                 # Phonix/config/<stem>_<mouse>.json
    runner: str               # scripts/<runner>.py
    kind: str                 # m0 | std | m5
    stage: int
    workflow_flag: bool = True
    sources: tuple[str, ...] = ()


_M5_SENSORY = ("M0_sensory_v1", "M1_action_kernel_v1", "M1_stimulus_kernel_v1", "M2_dynamic_block_length_v1")
_M5_PURE = ("Extended_action_v1", "Extended_WSLS_v1", "Pure_dynamic_block_length_v1")

MODELS: dict[str, Model] = {m.key: m for m in (
    Model("sensory_donor", None, "sensory + internal bias (M0, donor for M5 joints)",
          "M0_sensory_v1", "m0_sensory_v1", "run_m0_sliding_window", "m0", 1),
    Model("sensory_no_internal", 1, "sensory, no internal bias (kappa=1)",
          "M0_sensory_v1_kappa_fixed_1", "m0_sensory_v1_kappa_fixed_1",
          "run_m0_sensory_kappa_fixed_1_sliding_window", "m0", 1),
    Model("internal", 2, "internal bias only", "Pure_bias_v1", "pure_bias_v1",
          "run_pure_bias_sliding_window", "std", 1),
    Model("wsls_history", 3, "WSLS history", "Extended_WSLS_v1", "extended_wsls_v1",
          "run_extended_wsls_sliding_window", "std", 1),
    Model("action_history", 4, "action history", "Extended_action_v1", "extended_action_v1",
          "run_extended_action_sliding_window", "std", 1),
    Model("dynamic", 5, "dynamic block length", "Pure_dynamic_block_length_v1",
          "pure_dynamic_block_length_v1", "run_pure_dynamic_block_length_sliding_window", "std", 1),
    Model("sensory_action", 6, "sensory + action history", "M1_action_kernel_v1",
          "m1_action_kernel_v1", "run_m1_action_kernel_sliding_window", "std", 1, workflow_flag=False),
    Model("sensory_wsls", 7, "sensory + WSLS history", "M1_stimulus_kernel_v1",
          "m1_stimulus_kernel_v1", "run_m1_stimulus_kernel_sliding_window", "std", 1),
    Model("sensory_dynamic", 8, "sensory + dynamic", "M2_dynamic_block_length_v1",
          "m2_dynamic_block_length_v1", "run_m2_dynamic_block_length_sliding_window", "std", 1),
    Model("full", 9, "full joint (sensory+action+WSLS+dynamic+internal+lapse)",
          "M5_joint_dynamic_wslsHist_action_hist", "m5_joint_dynamic_wslsHist_action_hist_v1",
          "run_m5_joint_dynamic_wslsHist_action_hist_sliding_window", "m5", 2, sources=_M5_SENSORY),
    Model("full_no_sensory", 10, "full without sensory", "M5_pure_joint_dynamic_wslsHist_action_hist",
          "m5_pure_joint_dynamic_wslsHist_action_hist_v1",
          "run_m5_pure_joint_dynamic_wslsHist_action_hist_sliding_window", "m5", 2, sources=_M5_PURE),
    Model("full_no_action", 11, "full without action history", "M5_joint_dynamic_wslsHist",
          "m5_joint_dynamic_wslsHist_v1", "run_m5_joint_dynamic_wslsHist_sliding_window", "m5", 2,
          sources=_M5_SENSORY),
    Model("full_no_wsls", 12, "full without WSLS history", "M5_joint_dynamic_action_hist",
          "m5_joint_dynamic_action_hist_v1", "run_m5_joint_dynamic_action_hist_sliding_window", "m5", 2,
          sources=_M5_SENSORY),
    Model("full_no_dynamic", 13, "full without dynamic", "M5_joint_wslsHist_action_hist",
          "m5_joint_wslsHist_action_hist_v1", "run_m5_joint_wslsHist_action_hist_sliding_window", "m5", 2,
          sources=_M5_SENSORY),
    Model("full_no_internal", 14, "full without internal bias (kappa=1)",
          "M5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1",
          "m5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1_v1",
          "run_m5_joint_dynamic_wslsHist_action_hist_sliding_window", "m5", 2, sources=_M5_SENSORY),
    Model("full_no_short_lapse", 15, "full without short-category lapse",
          "M5_joint_dynamic_wslsHist_action_hist_no_short_lapse",
          "m5_joint_dynamic_wslsHist_action_hist_no_short_lapse_v1",
          "run_m5_joint_no_lapse_sliding_window", "m5", 2, sources=_M5_SENSORY),
    Model("full_no_long_lapse", 16, "full without long-category lapse",
          "M5_joint_dynamic_wslsHist_action_hist_no_long_lapse",
          "m5_joint_dynamic_wslsHist_action_hist_no_long_lapse_v1",
          "run_m5_joint_no_lapse_sliding_window", "m5", 2, sources=_M5_SENSORY),
)}

# MC16's complete list is identical to its previous one and all 17 models are
# complete locally (66/66 windows each), so MC16 is reused, not refitted.
MICE = ("MC06", "MC07", "MC08", "MC15", "MC17", "YH24LG")
RAW_DIR = {"MC06": "SCHR_MC06", "MC07": "SCHR_MC07", "MC08": "SCHR_MC08", "MC15": "MC15",
           "MC17": "MC17_SChR", "YH24LG": "YH24LG"}
