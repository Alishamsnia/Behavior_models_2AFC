#!/usr/bin/env bash
# MC16 Extended_action_v1. Options: --sliding-only (default), --with-single-session, --check-only.
exec bash "$(dirname "${BASH_SOURCE[0]}")/_mc16_mc17_launch.sh" MC16 extended_action Extended_action_v1 "$@"
