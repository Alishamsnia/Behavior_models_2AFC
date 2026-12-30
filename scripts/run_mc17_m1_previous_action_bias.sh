#!/usr/bin/env bash
# MC17 M1_previous_action_bias_v1. Options: --sliding-only (default), --with-single-session, --check-only.
exec bash "$(dirname "${BASH_SOURCE[0]}")/_mc16_mc17_launch.sh" MC17 m1_previous_action_bias M1_previous_action_bias_v1 "$@"
