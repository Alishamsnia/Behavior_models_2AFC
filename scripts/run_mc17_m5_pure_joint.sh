#!/usr/bin/env bash
# MC17 M5_pure_joint_dynamic_wslsHist_action_hist. Options: --sliding-only (default), --with-single-session, --check-only.
exec bash "$(dirname "${BASH_SOURCE[0]}")/_mc16_mc17_launch.sh" MC17 m5_pure_joint M5_pure_joint_dynamic_wslsHist_action_hist "$@"
