#!/usr/bin/env bash
# Live progress from this machine: complete windows per model x mouse on Phoenix + the job queue.
#   bash Phonix/cluster/status.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/phonix.env"
ssh -o BatchMode=yes "$REMOTE" "cd $REMOTE_BASE/results_sliding_window_phonix 2>/dev/null && for d in */*/; do
  t=\$(ls -d \$d/full_session_matched_v1/window_* 2>/dev/null | wc -l)
  c=\$(grep -l '\"status\": \"complete\"' \$d/full_session_matched_v1/window_*/window_manifest.json 2>/dev/null | wc -l)
  printf '%-58s started=%4s complete=%4s\n' \"\$d\" \$t \$c; done;
  echo; squeue -u \$USER -o '%.12i %.34j %.9T %.11M %.11l %.5C %R'"
