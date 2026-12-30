#!/usr/bin/env bash
# Queue for the three lapse-removed full-M5 variants on all six mice.
#
#   nohup bash scripts/run_m5_no_lapse_queue.sh > logs/m5_no_lapse_queue/nohup.out 2>&1 &
#   bash scripts/run_m5_no_lapse_queue.sh --status
#   bash scripts/run_m5_no_lapse_queue.sh --dry-run
#
# Jobs (one job = one variant x mouse x window, single-threaded), mouse-major so the slow
# MC16 windows start first: MC16 MC06 YH24LG MC07 MC08 MC17, each with none, no_short, no_long.
# VARIANTS="none" or MICE="MC06 MC07" restrict the plan.
# Per window, decided again at launch from its saved manifest:
#   complete -> skipped; being fitted by a live process -> skipped;
#   folder exists but not complete -> refitted with --overwrite (OVERWRITE_INCOMPLETE=0 skips);
#   no folder -> fitted with --resume.
# 'complete' is read from the manifest text only (as in run_m5_queue.sh). After a code or
# data change, check windows with the runner's --resume: it re-checks the fingerprint and
# every artifact checksum and REFUSES (errors on) stale windows; refit those with --overwrite.
# Each window also holds an exclusive lock in the runner, so a fit launched outside this
# queue can never be overwritten by it: the second process fails instead.
# Load: a new fit starts only while fewer than TARGET fits (any M5 launcher's,
# matched by "--window-id N --threads") run on the machine. Default 38.
# Same pattern as run_m5_queue.sh; that file and its models are not touched.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
LOG_ROOT=logs/m5_no_lapse_queue
TARGET="${TARGET:-38}"
OVERWRITE_INCOMPLETE="${OVERWRITE_INCOMPLETE:-1}"
PYTHON="${PYTHON:-python}"
MODE="${1:-run}"
read -r -a VARIANT_LIST <<<"${VARIANTS:-none no_short no_long}"
read -r -a MOUSE_LIST <<<"${MICE:-MC16 MC06 YH24LG MC07 MC08 MC17}"
mkdir -p "$LOG_ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""

declare -A RESULT=([none]=M5_joint_dynamic_wslsHist_action_hist_no_lapse
                   [no_short]=M5_joint_dynamic_wslsHist_action_hist_no_short_lapse
                   [no_long]=M5_joint_dynamic_wslsHist_action_hist_no_long_lapse)
declare -A NWIN=([MC06]=32 [MC07]=30 [MC08]=30 [MC16]=66 [MC17]=10 [YH24LG]=36)
for v in "${VARIANT_LIST[@]}"; do [[ -n ${RESULT[$v]:-} ]] || { echo "Unknown variant: $v" >&2; exit 2; }; done
for m in "${MOUSE_LIST[@]}"; do [[ -n ${NWIN[$m]:-} ]] || { echo "Unknown mouse: $m" >&2; exit 2; }; done

PLAN=()
for m in "${MOUSE_LIST[@]}"; do for v in "${VARIANT_LIST[@]}"; do PLAN+=("$v $m"); done; done

window_dir() {  # variant mouse w
  compgen -G "results_sliding_window/${RESULT[$1]}/$2/full_session_matched_v1/window_$(printf %03d "$3")_*" | head -1
}
busy() { pgrep -f "run_m5_joint_no_lapse\.py $2 $1 .*--window-id $3 --threads" >/dev/null; }
state() {
  local d; d=$(window_dir "$@")
  if [[ -n $d ]] && grep -q '"status": "complete"' "$d/window_manifest.json" 2>/dev/null; then echo complete
  elif busy "$@"; then echo busy
  elif [[ -n $d ]]; then echo incomplete
  else echo new; fi
}
running_fits() { pgrep -fc -- "--window-id [0-9]+ --threads" || true; }

if [[ $MODE == --status ]]; then
  printf "%-9s %-7s %9s %5s %11s %5s %6s\n" variant mouse complete busy incomplete new total
  for item in "${PLAN[@]}"; do
    read -r v m <<<"$item"; declare -A c=([complete]=0 [busy]=0 [incomplete]=0 [new]=0)
    for w in $(seq 1 "${NWIN[$m]}"); do s=$(state "$v" "$m" "$w"); c[$s]=$((c[$s]+1)); done
    printf "%-9s %-7s %9s %5s %11s %5s %6s\n" "$v" "$m" "${c[complete]}" "${c[busy]}" "${c[incomplete]}" "${c[new]}" "${NWIN[$m]}"
    unset c
  done
  echo "M5 fits running on this machine: $(running_fits) (target $TARGET)"
  echo "Recent: $(tail -n 3 "$LOG_ROOT/progress.log" 2>/dev/null | tr '\n' ' ')"
  exit 0
fi

run_job() {  # variant mouse w flag
  local v=$1 m=$2 w=$3 flag=$4 log
  mkdir -p "$LOG_ROOT/${v}_$m"; log="$LOG_ROOT/${v}_$m/window_$(printf %03d "$w").log"
  echo "===== $(date '+%F %T') $flag =====" >> "$log"
  "$PYTHON" -u extra_tools/run_m5_joint_no_lapse.py "$m" "$v" \
    --source-results-dir results_sliding_window --output-dir results_sliding_window \
    --window-id "$w" --threads 1 "$flag" >> "$log" 2>&1
  local rc=$?
  if (( rc == 0 )); then echo "$(date '+%F %T') OK    $v $m $w" >> "$LOG_ROOT/progress.log"
  else echo "$(date '+%F %T') FAIL  $v $m $w rc=$rc (see $log)" >> "$LOG_ROOT/progress.log"; fi
}

if [[ $MODE == --dry-run ]]; then
  for item in "${PLAN[@]}"; do read -r v m <<<"$item"
    for w in $(seq 1 "${NWIN[$m]}"); do s=$(state "$v" "$m" "$w")
      case $s in new) echo "fit       $v $m $w";; incomplete) echo "overwrite $v $m $w";; esac; done; done
  exit 0
fi
[[ $MODE == run ]] || { echo "Usage: $0 [--status|--dry-run]" >&2; exit 2; }

exec 8>"$LOG_ROOT/.lock"
flock -n 8 || { echo "run_m5_no_lapse_queue.sh is already running. Not starting." >&2; exit 3; }

echo "$(date '+%F %T') QUEUE START target=$TARGET variants=${VARIANT_LIST[*]} mice=${MOUSE_LIST[*]} pid=$$" >> "$LOG_ROOT/progress.log"
launched=0
for item in "${PLAN[@]}"; do
  read -r v m <<<"$item"
  for w in $(seq 1 "${NWIN[$m]}"); do
    until (( $(running_fits) < TARGET )); do sleep 10; done
    s=$(state "$v" "$m" "$w")
    case $s in
      complete|busy) continue ;;
      incomplete) (( OVERWRITE_INCOMPLETE )) || { echo "$(date '+%F %T') SKIP  $v $m $w incomplete" >> "$LOG_ROOT/progress.log"; continue; }
                  flag=--overwrite ;;
      new) flag=--resume ;;
    esac
    echo "$(date '+%F %T') START $v $m $w $flag" >> "$LOG_ROOT/progress.log"
    run_job "$v" "$m" "$w" "$flag" &
    launched=$((launched+1))
    sleep 2
  done
done
wait
ok=$(grep -c " OK " "$LOG_ROOT/progress.log"); fail=$(grep -c " FAIL " "$LOG_ROOT/progress.log")
echo "$(date '+%F %T') QUEUE DONE launched=$launched (log totals OK=$ok FAIL=$fail)" >> "$LOG_ROOT/progress.log"
