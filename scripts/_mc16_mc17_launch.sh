#!/usr/bin/env bash
# Shared launcher, called by scripts/run_mc16_<model>.sh and run_mc17_<model>.sh.
# Same settings as the YH24LG launchers (4 windows x 8 starts x 1 thread).
# M5 models: one single-threaded job per window, JOBS at a time (default 32).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
MOUSE="$1"; KEY="$2"; RESULT_DIR="$3"; MODE="${4:---sliding-only}"
[[ $# -le 4 ]] || { echo "Too many arguments" >&2; exit 2; }
case "$MODE" in --sliding-only|--with-single-session|--check-only) ;; *) echo "Unknown mode: $MODE (use --sliding-only, --with-single-session or --check-only)" >&2; exit 2 ;; esac
PYTHON="${PYTHON:-python}"
JOBS="${JOBS:-32}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 MOUSE KEY PYTHON
RUN=("$PYTHON" -u extra_tools/run_mc16_mc17.py "$MOUSE")
[[ "$MODE" == --check-only ]] && exec "${RUN[@]}" check "$KEY"
if [[ "$KEY" == m5_* && "$MODE" == --with-single-session ]]; then
  echo "M5 models have no single-session stage" >&2; exit 2
fi

LOG_DIR="results_sliding_window/$RESULT_DIR/$MOUSE"
mkdir -p "$LOG_DIR" logs/mc16_mc17
# One lock per model and mouse: blocks duplicate launches only. Different
# models or mice may run together (each uses up to 32 of the 40 cores).
LOCK="logs/mc16_mc17/.lock_${KEY}_${MOUSE}"
exec 9>"$LOCK"
flock -n 9 || { echo "$KEY is already running for $MOUSE ($LOCK). Not starting." >&2; exit 3; }

if [[ "$KEY" == m5_* ]]; then
  N="$("${RUN[@]}" windows)"
  export WLOG="logs/mc16_mc17/${KEY}_${MOUSE}"
  mkdir -p "$WLOG"
  one() {
    local w="$1" log
    log="$WLOG/window_$(printf %03d "$1").log"
    echo "===== $(date '+%F %T') =====" >> "$log"
    if "$PYTHON" -u extra_tools/run_mc16_mc17.py "$MOUSE" "$KEY" \
        --source-results-dir results_sliding_window --output-dir results_sliding_window \
        --window-id "$w" --threads 1 --resume >> "$log" 2>&1; then
      echo "$(date +%T) OK   $KEY $MOUSE window $w"
    else
      echo "$(date +%T) FAIL $KEY $MOUSE window $w (see $log)"; return 1
    fi
  }
  export -f one
  seq 1 "$N" | xargs -P "$JOBS" -I{} bash -c 'one {}' 2>&1 | tee -a "$LOG_DIR/full_run.log"
  exit
fi

# WINDOW_WORKERS x START_WORKERS must stay <= 32. Default 4 x 8: each window
# fits its 8 starts in parallel and waits for the slowest one. 32 x 1 fits each
# window's starts one after another on one core, so a core never waits on a
# slow start (best when a mouse has many windows, e.g. MC16's 66).
WINDOW_WORKERS="${WINDOW_WORKERS:-4}"; START_WORKERS="${START_WORKERS:-8}"
(( WINDOW_WORKERS * START_WORKERS <= 32 )) || { echo "WINDOW_WORKERS x START_WORKERS must be <= 32" >&2; exit 2; }
ARGS=(--sliding-output-dir results_sliding_window --single-output-dir results_single_session
      --window-parallel-workers "$WINDOW_WORKERS" --optimizer lbfgs --resume)
[[ "$MODE" == --sliding-only ]] && ARGS+=(--sliding-only)
if [[ "$KEY" == sensory ]]; then
  ARGS+=(--parallel-workers "$START_WORKERS" --cpu-threads-per-worker 1 --single-session-workers 4)
else
  ARGS+=(--rolling-workers "$START_WORKERS" --rolling-threads-per-worker 1
         --single-session-workers 32 --single-session-threads-per-worker 1)
fi
# Runners without a --workflow flag are full_session_matched by construction.
case "$KEY" in
  m1_action_kernel|m1_previous_*|m2_previous_*) ;;
  *) ARGS+=(--workflow full_session_matched) ;;
esac
"${RUN[@]}" "$KEY" "${ARGS[@]}" 2>&1 | tee -a "$LOG_DIR/full_run.log"
