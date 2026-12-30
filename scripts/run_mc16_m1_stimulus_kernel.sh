#!/usr/bin/env bash
# MC16 M1_stimulus_kernel_v1. Options: --sliding-only (default), --with-single-session, --check-only.
exec bash "$(dirname "${BASH_SOURCE[0]}")/_mc16_mc17_launch.sh" MC16 m1_stimulus_kernel M1_stimulus_kernel_v1 "$@"
