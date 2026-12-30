#!/usr/bin/env bash
# After forcing no-winner windows LOCALLY, send the M5 source results of one mouse back
# to Phoenix so stage 2 can start. Never deletes anything on either side.
#   bash Phonix/cluster/push_results.sh MOUSE [--go]       (dry run without --go)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/phonix.env"
MOUSE="$1"; GO="${2:-}"
DRY=(--dry-run); [[ "$GO" == --go ]] && DRY=()
SOURCES=(M0_sensory_v1 M1_action_kernel_v1 M1_stimulus_kernel_v1 M2_dynamic_block_length_v1
         Extended_action_v1 Extended_WSLS_v1 Pure_dynamic_block_length_v1)
for s in "${SOURCES[@]}"; do
  [[ -d "$LOCAL_RESULTS/$s/$MOUSE" ]] || { echo "missing locally: $s/$MOUSE" >&2; exit 1; }
  ssh -o BatchMode=yes "$REMOTE" "mkdir -p $REMOTE_BASE/results_sliding_window_phonix/$s"
  rsync -a -i "${DRY[@]}" "$LOCAL_RESULTS/$s/$MOUSE" "$REMOTE:scratch/phonix/results_sliding_window_phonix/$s/"
done
[[ ${#DRY[@]} -eq 0 ]] || echo "(dry run: add --go to send)"
