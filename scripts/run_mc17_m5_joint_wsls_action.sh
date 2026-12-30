#!/usr/bin/env bash
# MC17 M5_joint_wslsHist_action_hist. Options: --sliding-only (default), --with-single-session, --check-only.
exec bash "$(dirname "${BASH_SOURCE[0]}")/_mc16_mc17_launch.sh" MC17 m5_joint_wsls_action M5_joint_wslsHist_action_hist "$@"
