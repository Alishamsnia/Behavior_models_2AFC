#!/usr/bin/env bash
# MC16 M5_joint_dynamic_wslsHist_action_hist. Options: --sliding-only (default), --with-single-session, --check-only.
exec bash "$(dirname "${BASH_SOURCE[0]}")/_mc16_mc17_launch.sh" MC16 m5_joint_all M5_joint_dynamic_wslsHist_action_hist "$@"
