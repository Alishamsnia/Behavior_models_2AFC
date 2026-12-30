#!/usr/bin/env bash
# YH24LG M0: same full-session matched workflow and settings as MC subjects.
# Default: sliding windows only. Optional: --with-single-session or --check-only.
# No existing model/runner files or raw MATLAB files are edited.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
PYTHON="${PYTHON:-python}"
RAW_DATA_ROOT="${RAW_DATA_ROOT:-/home/ihsan/Desktop/data/Georgia_Tech/2AFC/Data/Behavior/YH24LG}"
MODE="${1:---sliding-only}"
if [[ $# -gt 1 ]]; then
  echo "Usage: bash scripts/run_yh24lg_sensory.sh [--sliding-only|--with-single-session|--check-only]" >&2
  exit 2
fi
case "$MODE" in
  --sliding-only|--with-single-session|--check-only) ;;
  *) echo "Unknown mode: $MODE" >&2; exit 2 ;;
esac

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
# Limit each start to one CPU thread; 4 windows x 8 starts = 32 fitting workers.
"$PYTHON" -u extra_tools/run_yh24lg_m0.py --prepare-only "$RAW_DATA_ROOT"
if [[ "$MODE" == --check-only ]]; then
  exit 0
fi

LOG_DIR="results_sliding_window/M0_sensory_v1/YH24LG"
mkdir -p "$LOG_DIR"
STAGE_ARGS=()
if [[ "$MODE" == --sliding-only ]]; then
  STAGE_ARGS=(--sliding-only)
fi

"$PYTHON" -u extra_tools/run_yh24lg_m0.py \
  --raw-data-root "$RAW_DATA_ROOT" \
  --registry config/m0_sensory_v1_yh24lg.json \
  --workflow full_session_matched \
  --sliding-output-dir results_sliding_window \
  --single-output-dir results_single_session \
  --window-parallel-workers 4 \
  --parallel-workers 8 \
  --cpu-threads-per-worker 1 \
  --single-session-workers 4 \
  --optimizer lbfgs \
  --resume \
  "${STAGE_ARGS[@]}" \
  2>&1 | tee -a "$LOG_DIR/full_run.log"
