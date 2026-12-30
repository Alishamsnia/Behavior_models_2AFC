#!/usr/bin/env bash
# MC17 Pure_action_v1. Options: --sliding-only (default), --with-single-session, --check-only.
exec bash "$(dirname "${BASH_SOURCE[0]}")/_mc16_mc17_launch.sh" MC17 pure_action Pure_action_v1 "$@"
