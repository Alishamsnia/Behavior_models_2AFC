#!/usr/bin/env bash
# MC16 M2_dynamic_block_length_v1. Options: --sliding-only (default), --with-single-session, --check-only.
exec bash "$(dirname "${BASH_SOURCE[0]}")/_mc16_mc17_launch.sh" MC16 m2_dynamic M2_dynamic_block_length_v1 "$@"
