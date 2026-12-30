#!/usr/bin/env bash
# Subjects run in sequence; each subject uses the flat pool internally.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUBJECTS=("$@")
[[ ${#SUBJECTS[@]} -gt 0 ]] || SUBJECTS=(MC06 MC07 MC08 MC16 MC17 YH24LG)
for mouse in "${SUBJECTS[@]}"; do
  bash "$SCRIPT_DIR/run_extended_wsls_two_rates_flat_pool.sh" "$mouse"
done
