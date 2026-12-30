#!/usr/bin/env bash
# Free files on Phoenix scratch (quota: 1,000,000 files) by deleting ONE model x mouse
# results folder there, only after verifying that the local copy already has every file
# with identical content. Dry by default.
#   bash Phonix/cluster/prune.sh MODEL_ID MOUSE [--go]
# Never prune M5 source models of a mouse whose stage 2 is not finished.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/phonix.env"
MODEL="$1"; MOUSE="$2"; GO="${3:-}"
[[ "$MOUSE" != MC16 ]] || { echo "MC16 is never on the cluster" >&2; exit 2; }
R="scratch/phonix/results_sliding_window_phonix/$MODEL/$MOUSE"
[[ -d "$LOCAL_RESULTS/$MODEL/$MOUSE" ]] || { echo "no local copy: $LOCAL_RESULTS/$MODEL/$MOUSE" >&2; exit 1; }
# --checksum dry-run from cluster to local: any listed file is missing or different locally.
pending=$(rsync -a -n --checksum -i "$REMOTE:$R/" "$LOCAL_RESULTS/$MODEL/$MOUSE/" | grep -v '^\.d' || true)
if [[ -n "$pending" ]]; then
  echo "NOT pruning: local copy is missing or differs for:"; echo "$pending" | head -20; exit 1
fi
n=$(ssh -o BatchMode=yes "$REMOTE" "find $R -type f | wc -l")
echo "local copy verified; $n files in $R"
if [[ "$GO" == --go ]]; then
  ssh -o BatchMode=yes "$REMOTE" "rm -rf $R" && echo "deleted on cluster: $R"
else
  echo "(dry run: add --go to delete on the cluster)"
fi
