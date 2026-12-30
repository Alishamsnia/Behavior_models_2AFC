#!/usr/bin/env bash
# MC16 M1_previous_wsls_bias_v1. Options: --sliding-only (default), --with-single-session, --check-only.
exec bash "$(dirname "${BASH_SOURCE[0]}")/_mc16_mc17_launch.sh" MC16 m1_previous_wsls_bias M1_previous_wsls_bias_v1 "$@"
