#!/usr/bin/env bash
# MC16 Pure_WSLS_v1. Options: --sliding-only (default), --with-single-session, --check-only.
exec bash "$(dirname "${BASH_SOURCE[0]}")/_mc16_mc17_launch.sh" MC16 pure_wsls Pure_WSLS_v1 "$@"
