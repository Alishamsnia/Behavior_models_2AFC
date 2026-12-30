#!/usr/bin/env bash
# M0_sensory_v1_kappa_fixed_1: M0 with kappa fixed at 1, fitted exactly like M0
# (full-session matched 9/3/1 windows, 8 starts, L-BFGS 250 steps, same checks).
#
#   bash scripts/run_m0_sensory_kappa_fixed_1.sh MOUSE [--sliding-only|--with-single-session|--check-only]
#
# MOUSE: MC06 MC07 MC08 MC16 MC17 YH24LG. Default mode: --sliding-only.
# CPU: WINDOW_WORKERS x START_WORKERS (default 4 x 8 = 32 single-thread workers).
# Safe to rerun: --resume skips finished windows/sessions. One lock per mouse.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
[[ $# -ge 1 && $# -le 2 ]] || { echo "Usage: $0 MOUSE [--sliding-only|--with-single-session|--check-only]" >&2; exit 2; }
MOUSE="$1"; MODE="${2:---sliding-only}"
DATA="/home/ihsan/Desktop/data/Georgia_Tech/2AFC/Data/Behavior"
case "$MOUSE" in
  MC06|MC07) SUFFIX="_${MOUSE,,}"; RAW_DEFAULT="$DATA/SCHR_$MOUSE" ;;
  MC08)      SUFFIX="";            RAW_DEFAULT="$DATA/SCHR_MC08" ;;
  MC16|MC17) SUFFIX="_${MOUSE,,}"; RAW_DEFAULT="$DATA/${MOUSE}_SChR" ;;
  YH24LG)    SUFFIX="_yh24lg";     RAW_DEFAULT="$DATA/YH24LG" ;;
  *) echo "Unknown mouse: $MOUSE (use MC06 MC07 MC08 MC16 MC17 YH24LG)" >&2; exit 2 ;;
esac
case "$MODE" in --sliding-only|--with-single-session|--check-only) ;; *) echo "Unknown mode: $MODE" >&2; exit 2 ;; esac
RAW_DATA_ROOT="${RAW_DATA_ROOT:-$RAW_DEFAULT}"
REGISTRY="config/m0_sensory_v1_kappa_fixed_1${SUFFIX}.json"
PYTHON="${PYTHON:-python}"
RUNNER=scripts/run_m0_sensory_kappa_fixed_1_sliding_window.py
WINDOW_WORKERS="${WINDOW_WORKERS:-4}"; START_WORKERS="${START_WORKERS:-8}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1

"$PYTHON" -u "$RUNNER" check --registry "$REGISTRY"
[[ "$MODE" == --check-only ]] && exit 0

LOG_DIR="results_sliding_window/M0_sensory_v1_kappa_fixed_1/$MOUSE"
mkdir -p "$LOG_DIR" logs/m0_kappa_fixed_1
exec 9>"logs/m0_kappa_fixed_1/.lock_$MOUSE"
flock -n 9 || { echo "M0 kappa-fixed is already running for $MOUSE. Not starting." >&2; exit 3; }

ARGS=(--raw-data-root "$RAW_DATA_ROOT" --registry "$REGISTRY"
      --workflow full_session_matched
      --sliding-output-dir results_sliding_window --single-output-dir results_single_session
      --window-parallel-workers "$WINDOW_WORKERS" --parallel-workers "$START_WORKERS"
      --cpu-threads-per-worker 1 --single-session-workers "${SINGLE_WORKERS:-4}"
      --optimizer lbfgs --resume)
[[ "$MODE" == --sliding-only ]] && ARGS+=(--sliding-only)
echo "===== $(date '+%F %T') $MOUSE $MODE =====" >> "$LOG_DIR/full_run.log"
"$PYTHON" -u "$RUNNER" "${ARGS[@]}" 2>&1 | tee -a "$LOG_DIR/full_run.log"
