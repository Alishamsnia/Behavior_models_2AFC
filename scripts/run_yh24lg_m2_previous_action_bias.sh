#!/usr/bin/env bash
# YH24LG M2_dynamic_previous_action_bias_v1: four windows x eight starts x one thread; existing runner unchanged.
# Default: sliding windows only. Optional: --with-single-session or --check-only.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
PYTHON="${PYTHON:-python}"
RAW_DATA_ROOT="${RAW_DATA_ROOT:-/home/ihsan/Desktop/data/Georgia_Tech/2AFC/Data/Behavior/YH24LG}"
MODE="${1:---sliding-only}"
if [[ $# -gt 1 ]]; then
  echo "Usage: bash scripts/run_yh24lg_m2_previous_action_bias.sh [--sliding-only|--with-single-session|--check-only]" >&2
  exit 2
fi
case "$MODE" in
  --sliding-only|--with-single-session|--check-only) ;;
  *) echo "Unknown mode: $MODE" >&2; exit 2 ;;
esac
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
if [[ "$MODE" == --check-only ]]; then
  exec "$PYTHON" -u extra_tools/run_yh24lg_expanded.py --check-only m2_previous_action_bias
fi
LOG_DIR="results_sliding_window/M2_dynamic_previous_action_bias_v1/YH24LG"
mkdir -p "$LOG_DIR"
STAGE_ARGS=()
if [[ "$MODE" == --sliding-only ]]; then
  STAGE_ARGS=(--sliding-only)
fi
"$PYTHON" -u extra_tools/run_yh24lg_expanded.py m2_previous_action_bias \
  --raw-data-root "$RAW_DATA_ROOT" \
  --registry config/m2_dynamic_previous_action_bias_v1_yh24lg.json \
  --sliding-output-dir results_sliding_window \
  --single-output-dir results_single_session \
  --window-parallel-workers 4 \
  --rolling-workers 8 \
  --rolling-threads-per-worker 1 \
  --single-session-workers 32 \
  --single-session-threads-per-worker 1 \
  --optimizer lbfgs \
  --resume \
  "${STAGE_ARGS[@]}" \
  2>&1 | tee -a "$LOG_DIR/full_run.log"
