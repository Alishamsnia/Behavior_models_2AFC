#!/usr/bin/env bash
# Copy code + Phonix configs (+ raw data with --data) to Phoenix scratch. Nothing is run there.
#   bash Phonix/cluster/push.sh [--data] [--dry-run]
# Code goes to ~/scratch/phonix/repo with the SAME relative layout as here, so the
# resume fingerprint (sha256 of src/*.py) matches; push.sh prints both hashes.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/phonix.env"
DATA=0; DRY=()
for a in "$@"; do case "$a" in --data) DATA=1 ;; --dry-run) DRY=(--dry-run) ;; *) echo "unknown $a" >&2; exit 2 ;; esac; done
ssh -o BatchMode=yes "$REMOTE" "mkdir -p $REMOTE_BASE/{repo,data,results_sliding_window_phonix,logs}"
cd "$LOCAL_REPO"
rsync -a --delete "${DRY[@]}" --exclude='__pycache__/' --exclude='*.pyc' -R \
  src scripts extra_tools isolated_models model_extensions config pyproject.toml \
  Phonix/tools Phonix/config Phonix/cluster "$REMOTE:scratch/phonix/repo/"
if (( DATA )); then
  for m in "${MICE[@]}"; do
    rsync -a "${DRY[@]}" "$LOCAL_DATA/${RAW_DIR[$m]}" "$REMOTE:scratch/phonix/data/"
  done
fi
local_hash=$(python -c "import sys;sys.path.insert(0,'scripts');from _resume_staleness import source_code_sha256 as h;from pathlib import Path;print(h(Path('src')))")
remote_hash=$(ssh -o BatchMode=yes "$REMOTE" "cd $REMOTE_BASE/repo && $REMOTE_PY -c \"import sys;sys.path.insert(0,'scripts');from _resume_staleness import source_code_sha256 as h;from pathlib import Path;print(h(Path('src')))\"")
echo "src hash local=$local_hash remote=$remote_hash"
[[ ${#DRY[@]} -gt 0 || "$local_hash" == "$remote_hash" ]] || { echo "SOURCE HASH MISMATCH" >&2; exit 1; }
