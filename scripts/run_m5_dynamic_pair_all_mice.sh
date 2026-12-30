#!/usr/bin/env bash
# Run the two remaining M5 models (dynamic+action, dynamic+WSLS) for all four
# mice and every window, as one shared job queue on N cores (default 35).
# Each job = one (model, mouse, window), single-threaded; when a job finishes,
# xargs immediately starts the next one from the queue.
#
#   bash scripts/run_m5_dynamic_pair_all_mice.sh                 # fit/resume all 256
#   JOBS=30 bash scripts/run_m5_dynamic_pair_all_mice.sh         # other worker count
#   MODE=overwrite ONLY=list.txt bash scripts/run_m5_dynamic_pair_all_mice.sh
#       # refit only the jobs in list.txt ("dyn_action MC06 17" per line) from scratch
#
# Safety (added after the 2026-11-17 duplicate-launch incident):
#   * an exclusive lock refuses a second concurrent launch;
#   * logs are appended, never truncated; each pass gets its own progress file.
# MODE=resume (default) skips windows whose saved result passes the runner's
# own manifest + fingerprint + sha256 check, fits windows that do not exist,
# and FAILS on incomplete windows (refit those with MODE=overwrite).
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

JOBS="${JOBS:-35}"
MODE="${MODE:-resume}"
ONLY="${ONLY:-}"
PASS="${PASS:-$(date +%Y%m%d_%H%M%S)_$MODE}"
case "$MODE" in resume|overwrite) ;; *) echo "MODE must be resume or overwrite" >&2; exit 2 ;; esac
[[ "$MODE" == overwrite && -z "$ONLY" ]] && { echo "MODE=overwrite requires ONLY=<list file>" >&2; exit 2; }

DATA=/home/ihsan/Desktop/data/Georgia_Tech/2AFC/Data/Behavior
LOG_ROOT=logs/m5_dynamic_pair
mkdir -p "$LOG_ROOT"

exec 9>"$LOG_ROOT/.lock"
if ! flock -n 9; then
  echo "Another run_m5_dynamic_pair_all_mice.sh is already running (lock $LOG_ROOT/.lock). Not starting." >&2
  exit 3
fi

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg DATA LOG_ROOT MODE

# mouse  raw-data-dir  config-suffix  n-windows
MICE=(
  "MC06   SCHR_MC06  _mc06    32"
  "MC07   SCHR_MC07  _mc07    30"
  "MC08   SCHR_MC08  -        30"
  "YH24LG YH24LG     _yh24lg  36"
)
# model tag  runner module  config prefix
MODELS=(
  "dyn_action  run_m5_joint_dynamic_action_hist_sliding_window  m5_joint_dynamic_action_hist_v1"
  "dyn_wsls    run_m5_joint_dynamic_wslsHist_sliding_window     m5_joint_dynamic_wslsHist_v1"
)

# Build the queue, interleaving window IDs so all mice/models progress together.
QUEUE="$LOG_ROOT/queue_$PASS.txt"
: > "$QUEUE"
for w in $(seq 1 36); do
  for mrow in "${MICE[@]}"; do
    read -r mouse dir suffix nwin <<<"$mrow"
    [[ "$suffix" == "-" ]] && suffix=""
    (( w > nwin )) && continue
    for model_row in "${MODELS[@]}"; do
      read -r tag runner prefix <<<"$model_row"
      if [[ -n "$ONLY" ]] && ! grep -qxE "$tag[[:space:]]+$mouse[[:space:]]+0*$w" "$ONLY"; then continue; fi
      echo "$tag $runner config/${prefix}${suffix}.json $mouse $dir $w" >> "$QUEUE"
    done
  done
done
PROGRESS="$LOG_ROOT/progress_$PASS.log"
echo "$(date '+%F %T') pass=$PASS mode=$MODE jobs=$(wc -l < "$QUEUE") workers=$JOBS" | tee -a "$PROGRESS"

run_one() {
  local tag=$1 runner=$2 registry=$3 mouse=$4 dir=$5 w=$6
  local logdir="$LOG_ROOT/${tag}_${mouse}"
  mkdir -p "$logdir"
  local log="$logdir/window_$(printf %03d "$w").log"
  # YH24LG needs its filename adapter imported first; other mice do not.
  local pre=""
  [[ "$mouse" == YH24LG ]] && pre="import run_yh24lg_m0; "
  echo "===== $(date '+%F %T') mode=$MODE pid=$$ =====" >> "$log"
  if PYTHONPATH=extra_tools:src:scripts python -u -c \
      "${pre}import ${runner} as r; raise SystemExit(r.main())" \
      --raw-data-root "$DATA/$dir" \
      --registry "$registry" \
      --source-results-dir results_sliding_window \
      --output-dir results_sliding_window \
      --window-id "$w" --threads 1 "--$MODE" \
      >> "$log" 2>&1; then
    echo "$(date +%T) OK   $tag $mouse $w"
  else
    echo "$(date +%T) FAIL $tag $mouse $w  (see $log)"
  fi
}
export -f run_one

xargs -P "$JOBS" -L 1 bash -c 'run_one "$@"' _ < "$QUEUE" | tee -a "$PROGRESS"

echo "$(date '+%F %T') pass=$PASS finished: OK=$(grep -c ' OK ' "$PROGRESS") FAIL=$(grep -c ' FAIL ' "$PROGRESS")" | tee -a "$PROGRESS"
grep ' FAIL ' "$PROGRESS" | awk '{print $3, $4, $5}' > "$LOG_ROOT/failed_$PASS.txt"
[[ -s "$LOG_ROOT/failed_$PASS.txt" ]] && exit 1 || exit 0
