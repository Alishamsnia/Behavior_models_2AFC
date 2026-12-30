#!/usr/bin/env bash
# MC17 M5 joint model with kappa fixed to 1; uses the standard M5 window launcher.
exec bash "$(dirname "${BASH_SOURCE[0]}")/_mc16_mc17_launch.sh" MC17 m5_joint_all_kappa_fixed_1 M5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1 "$@"
