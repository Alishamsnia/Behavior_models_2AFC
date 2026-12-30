#!/usr/bin/env bash
# Pure_bias_v1: no sensory evidence, no history; internal bias kappa + category lapses.
# Fitted exactly like the prior-only family (full-session matched 9/3/1 windows,
# 8 starts, L-BFGS 250 steps, same convergence checks, session fine-tuning).
#
#   bash scripts/run_pure_bias.sh MOUSE [--with-single-session|--sliding-only|--check-only|--verify-only]
#
# MOUSE: MC06 MC07 MC08 MC16 MC17 YH24LG. Default: --with-single-session.
# CPU: WINDOW_WORKERS x START_WORKERS (default 4 x 8 = 32 single-thread workers).
# Safe to rerun: --resume skips finished windows/sessions. One lock per mouse.
# After fitting, every window is checked against the closed-form optimum.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
[[ $# -ge 1 && $# -le 2 ]] || { echo "Usage: $0 MOUSE [--with-single-session|--sliding-only|--check-only|--verify-only]" >&2; exit 2; }
MOUSE="$1"; MODE="${2:---with-single-session}"
case "$MOUSE" in MC06|MC07|MC08|MC16|MC17|YH24LG) ;; *) echo "Unknown mouse: $MOUSE" >&2; exit 2 ;; esac
case "$MODE" in --with-single-session|--sliding-only|--check-only|--verify-only) ;; *) echo "Unknown mode: $MODE" >&2; exit 2 ;; esac
PYTHON="${PYTHON:-python}"
WINDOW_WORKERS="${WINDOW_WORKERS:-4}"; START_WORKERS="${START_WORKERS:-8}"
(( WINDOW_WORKERS * START_WORKERS <= 32 )) || { echo "WINDOW_WORKERS x START_WORKERS must be <= 32" >&2; exit 2; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
# CPU-only model. Hiding the GPU stops torch's backward pass from probing CUDA
# (with a driver/library version mismatch that probe prints "CUDA initialization:
# Error 804" for every start; harmless, but it floods the log).
export CUDA_VISIBLE_DEVICES=""
RUN=("$PYTHON" -u extra_tools/run_pure_bias.py "$MOUSE")

if [[ "$MODE" == --check-only ]]; then exec "${RUN[@]}" check; fi
if [[ "$MODE" == --verify-only ]]; then exec "${RUN[@]}" verify; fi

LOG_DIR="results_sliding_window/Pure_bias_v1/$MOUSE"
mkdir -p "$LOG_DIR" logs/pure_bias
exec 9>"logs/pure_bias/.lock_$MOUSE"
flock -n 9 || { echo "Pure_bias is already running for $MOUSE. Not starting." >&2; exit 3; }

ARGS=(--sliding-output-dir results_sliding_window --single-output-dir results_single_session
      --window-parallel-workers "$WINDOW_WORKERS" --rolling-workers "$START_WORKERS"
      --rolling-threads-per-worker 1 --single-session-workers 32
      --single-session-threads-per-worker 1 --optimizer lbfgs --resume)
[[ "$MODE" == --sliding-only ]] && ARGS+=(--sliding-only)
echo "===== $(date '+%F %T') $MOUSE $MODE =====" >> "$LOG_DIR/full_run.log"
"${RUN[@]}" run "${ARGS[@]}" 2>&1 | tee -a "$LOG_DIR/full_run.log"

# Verify, and repair once if needed. --resume already refits every window that
# is missing, interrupted, has a changed/partial artifact or stale settings.
# The only case it would skip is a window marked complete whose winner misses
# the closed-form optimum (MISMATCH): that window is moved (not deleted) to
# quarantine_<time>/ and refitted. Its matched session is refitted too, because
# the session's saved run context includes its window-derived start. Fits are
# deterministic, so a window that mismatches again is reported, not looped on.
VERIFY_OUT="$(mktemp)"; trap 'rm -f "$VERIFY_OUT"' EXIT
verify() { "${RUN[@]}" verify 2>&1 | tee -a "$LOG_DIR/full_run.log" | tee "$VERIFY_OUT"; return "${PIPESTATUS[0]}"; }
if ! verify; then
  QUARANTINE="$LOG_DIR/quarantine_$(date '+%Y%m%d_%H%M%S')"
  for id in $(awk '$1=="MISMATCH"{print $3}' "$VERIFY_OUT"); do
    for dir in "$LOG_DIR"/full_session_matched_v1/window_"$id"_*; do
      [[ -d "$dir" ]] || continue
      mkdir -p "$QUARANTINE"; mv "$dir" "$QUARANTINE/"
      echo "repair: moved $(basename "$dir") to $QUARANTINE" | tee -a "$LOG_DIR/full_run.log"
    done
  done
  echo "===== $(date '+%F %T') $MOUSE repair pass =====" | tee -a "$LOG_DIR/full_run.log"
  "${RUN[@]}" run "${ARGS[@]}" 2>&1 | tee -a "$LOG_DIR/full_run.log"
  verify || { echo "PURE_BIAS $MOUSE: problems remain after one repair pass (see above)." | tee -a "$LOG_DIR/full_run.log" >&2; exit 1; }
fi
echo "PURE_BIAS $MOUSE: all windows complete, current and at the closed-form optimum." | tee -a "$LOG_DIR/full_run.log"
