#!/usr/bin/env bash
# MC17 M1_action_kernel_v1. Options: --sliding-only (default), --with-single-session, --check-only.
exec bash "$(dirname "${BASH_SOURCE[0]}")/_mc16_mc17_launch.sh" MC17 m1_action_kernel M1_action_kernel_v1 "$@"
