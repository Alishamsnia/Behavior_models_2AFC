#!/usr/bin/env bash
# MC17 M2_dynamic_previous_action_bias_v1. Options: --sliding-only (default), --with-single-session, --check-only.
exec bash "$(dirname "${BASH_SOURCE[0]}")/_mc16_mc17_launch.sh" MC17 m2_previous_action_bias M2_dynamic_previous_action_bias_v1 "$@"
