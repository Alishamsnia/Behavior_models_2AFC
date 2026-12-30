#!/usr/bin/env bash
# Copy results from Phoenix into results_sliding_window_phonix/ (logs into Phonix/cluster_logs/). Never deletes anything locally.
#   bash Phonix/cluster/pull.sh [--dry-run]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/phonix.env"
mkdir -p "$LOCAL_RESULTS" "$LOCAL_LOGS"
rsync -a "$@" "$REMOTE:scratch/phonix/results_sliding_window_phonix/" "$LOCAL_RESULTS/"
rsync -a "$@" "$REMOTE:scratch/phonix/logs/" "$LOCAL_LOGS/"
du -sh "$LOCAL_RESULTS"
