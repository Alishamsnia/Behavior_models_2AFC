#!/usr/bin/env bash
# One shared queue for all remaining M5 windows, keeping TARGET fits running.
#
#   nohup bash scripts/run_m5_queue.sh > logs/m5_queue/nohup.out 2>&1 &   # start (survives logout)
#   bash scripts/run_m5_queue.sh --status                                  # progress table, any time
#   bash scripts/run_m5_queue.sh --dry-run                                 # what would be launched now
#
# Jobs (one job = one model x mouse x window, single-threaded), in this order:
#   1. MC17: the five joint models and kappa-fixed
#   2. kappa-fixed for MC06, MC07, MC08, YH24LG
#   3. MC16: kappa-fixed and the five joint models
# At launch time each window is decided again from its saved manifest:
#   complete                       -> skipped (no Python started)
#   being fitted by a live process -> skipped (never touched; e.g. your own launchers)
#   folder exists, not complete    -> refitted with --overwrite (an M5 window cannot
#                                     continue mid-fit; set OVERWRITE_INCOMPLETE=0 to skip)
#   no folder                      -> fitted with --resume
# Load: a new fit starts only while fewer than TARGET M5 fits (anyone's) run on
# the machine. Default 38 of 40 cores. Failures are logged, never retried in a loop.
# M5 fingerprints hash src/*.py and the runner .py only: this file changes no result.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
DATA=/home/ihsan/Desktop/data/Georgia_Tech/2AFC/Data/Behavior
LOG_ROOT=logs/m5_queue
TARGET="${TARGET:-38}"
OVERWRITE_INCOMPLETE="${OVERWRITE_INCOMPLETE:-1}"
PYTHON="${PYTHON:-python}"
MODE="${1:-run}"
mkdir -p "$LOG_ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""

# key  result-dir  runner-module (for MC06/07/08/YH24LG)  config-stem
MODELS=(
  "m5_joint_all                M5_joint_dynamic_wslsHist_action_hist                 m5_joint_dynamic_wslsHist_action_hist                m5_joint_dynamic_wslsHist_action_hist_v1"
  "m5_joint_wsls_action        M5_joint_wslsHist_action_hist                         m5_joint_wslsHist_action_hist                        m5_joint_wslsHist_action_hist_v1"
  "m5_joint_dynamic_action     M5_joint_dynamic_action_hist                          m5_joint_dynamic_action_hist                         m5_joint_dynamic_action_hist_v1"
  "m5_joint_dynamic_wsls       M5_joint_dynamic_wslsHist                             m5_joint_dynamic_wslsHist                            m5_joint_dynamic_wslsHist_v1"
  "m5_pure_joint               M5_pure_joint_dynamic_wslsHist_action_hist            m5_pure_joint_dynamic_wslsHist_action_hist           m5_pure_joint_dynamic_wslsHist_action_hist_v1"
  "m5_joint_all_kappa_fixed_1  M5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1   m5_joint_dynamic_wslsHist_action_hist                m5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1_v1"
)
declare -A NWIN=([MC06]=32 [MC07]=30 [MC08]=30 [MC16]=66 [MC17]=10 [YH24LG]=36)
declare -A RAW=([MC06]=SCHR_MC06 [MC07]=SCHR_MC07 [MC08]=SCHR_MC08 [YH24LG]=YH24LG)
declare -A SUFFIX=([MC06]=_mc06 [MC07]=_mc07 [MC08]= [YH24LG]=_yh24lg)
model_row() { local r; for r in "${MODELS[@]}"; do [[ ${r%% *} == "$1" ]] && { echo "$r"; return; }; done; }

# The queue, in order: "key mouse".
PLAN=()
for k in m5_joint_all m5_joint_wsls_action m5_joint_dynamic_action m5_joint_dynamic_wsls m5_pure_joint m5_joint_all_kappa_fixed_1; do PLAN+=("$k MC17"); done
for m in MC06 MC07 MC08 YH24LG; do PLAN+=("m5_joint_all_kappa_fixed_1 $m"); done
for k in m5_joint_all_kappa_fixed_1 m5_joint_all m5_joint_wsls_action m5_joint_dynamic_action m5_joint_dynamic_wsls m5_pure_joint; do PLAN+=("$k MC16"); done

window_dir() {  # key mouse w -> existing window folder or ""
  local result; result=$(model_row "$1" | awk '{print $2}')
  compgen -G "results_sliding_window/$result/$2/full_session_matched_v1/window_$(printf %03d "$3")_*" | head -1
}
busy() {  # key mouse w: is a live process fitting this window?
  local key=$1 mouse=$2 w=$3 stem cfg
  pgrep -f "run_mc16_mc17\.py $mouse $key --.*--window-id $w --threads" >/dev/null && return 0
  [[ $mouse == MC16 || $mouse == MC17 ]] && return 1
  stem=$(model_row "$key" | awk '{print $4}'); cfg="config/${stem}${SUFFIX[$mouse]}.json"
  pgrep -f -- "--registry $cfg .*--window-id $w --threads" >/dev/null
}
state() {  # complete | busy | incomplete | new
  local d; d=$(window_dir "$@")
  if [[ -n $d ]] && grep -q '"status": "complete"' "$d/window_manifest.json" 2>/dev/null; then echo complete
  elif busy "$@"; then echo busy
  elif [[ -n $d ]]; then echo incomplete
  else echo new; fi
}
running_fits() { pgrep -fc -- "--window-id [0-9]+ --threads" || true; }
other_launchers() { pgrep -f "_mc16_mc17_launch\.sh|xargs -P [0-9]+ -I\{\} bash -c (one|m5k_one)|run_m5_(pure_joint|dynamic_pair)_all_mice\.sh" || true; }

if [[ $MODE == --status ]]; then
  printf "%-28s %-7s %9s %5s %11s %5s %6s\n" model mouse complete busy incomplete new total
  for item in "${PLAN[@]}"; do
    read -r key mouse <<<"$item"; declare -A c=([complete]=0 [busy]=0 [incomplete]=0 [new]=0)
    for w in $(seq 1 "${NWIN[$mouse]}"); do s=$(state "$key" "$mouse" "$w"); c[$s]=$((c[$s]+1)); done
    printf "%-28s %-7s %9s %5s %11s %5s %6s\n" "$key" "$mouse" "${c[complete]}" "${c[busy]}" "${c[incomplete]}" "${c[new]}" "${NWIN[$mouse]}"
    unset c
  done
  echo "M5 fits running on this machine: $(running_fits) (target $TARGET)"
  echo "Recent: $(tail -n 3 "$LOG_ROOT/progress.log" 2>/dev/null | tr '\n' ' ')"
  exit 0
fi

run_job() {  # key mouse w flag
  local key=$1 mouse=$2 w=$3 flag=$4 row runner stem log
  row=$(model_row "$key"); runner=$(awk '{print $3}' <<<"$row"); stem=$(awk '{print $4}' <<<"$row")
  mkdir -p "$LOG_ROOT/${key}_$mouse"; log="$LOG_ROOT/${key}_$mouse/window_$(printf %03d "$w").log"
  echo "===== $(date '+%F %T') $flag =====" >> "$log"
  local common=(--source-results-dir results_sliding_window --output-dir results_sliding_window --window-id "$w" --threads 1 "$flag")
  if [[ $mouse == MC16 || $mouse == MC17 ]]; then
    "$PYTHON" -u extra_tools/run_mc16_mc17.py "$mouse" "$key" "${common[@]}" >> "$log" 2>&1
  else
    local pre=""; [[ $mouse == YH24LG ]] && pre="import run_yh24lg_m0; "
    PYTHONPATH=extra_tools:src:scripts "$PYTHON" -u -c "${pre}import run_${runner}_sliding_window as r; raise SystemExit(r.main())" \
      --raw-data-root "$DATA/${RAW[$mouse]}" --registry "config/${stem}${SUFFIX[$mouse]}.json" "${common[@]}" >> "$log" 2>&1
  fi
  local rc=$?
  if (( rc == 0 )); then echo "$(date '+%F %T') OK    $key $mouse $w" >> "$LOG_ROOT/progress.log"
  else echo "$(date '+%F %T') FAIL  $key $mouse $w rc=$rc (see $log)" >> "$LOG_ROOT/progress.log"; fi
}

if [[ $MODE == --dry-run ]]; then
  for item in "${PLAN[@]}"; do read -r key mouse <<<"$item"
    for w in $(seq 1 "${NWIN[$mouse]}"); do s=$(state "$key" "$mouse" "$w")
      case $s in new) echo "fit       $key $mouse $w";; incomplete) echo "overwrite $key $mouse $w";; esac; done; done
  exit 0
fi
[[ $MODE == run ]] || { echo "Usage: $0 [--status|--dry-run]" >&2; exit 2; }

exec 8>"$LOG_ROOT/.lock"
flock -n 8 || { echo "run_m5_queue.sh is already running. Not starting." >&2; exit 3; }
if [[ -n "$(other_launchers)" ]]; then
  echo "Other M5 launchers are still running and could start the same windows:" >&2
  ps -o pid,args -p "$(other_launchers | paste -sd,)" >&2
  echo "Stop the launchers only (their running fits continue): kill $(other_launchers | tr '\n' ' ')" >&2
  exit 3
fi

echo "$(date '+%F %T') QUEUE START target=$TARGET overwrite_incomplete=$OVERWRITE_INCOMPLETE pid=$$" >> "$LOG_ROOT/progress.log"
launched=0
for item in "${PLAN[@]}"; do
  read -r key mouse <<<"$item"
  for w in $(seq 1 "${NWIN[$mouse]}"); do
    until (( $(running_fits) < TARGET )); do sleep 10; done
    s=$(state "$key" "$mouse" "$w")
    case $s in
      complete|busy) continue ;;
      incomplete) (( OVERWRITE_INCOMPLETE )) || { echo "$(date '+%F %T') SKIP  $key $mouse $w incomplete" >> "$LOG_ROOT/progress.log"; continue; }
                  flag=--overwrite ;;
      new) flag=--resume ;;
    esac
    echo "$(date '+%F %T') START $key $mouse $w $flag" >> "$LOG_ROOT/progress.log"
    run_job "$key" "$mouse" "$w" "$flag" &   # inherits the queue lock until it ends
    launched=$((launched+1))
    sleep 2   # let the new process appear before counting again
  done
done
wait
ok=$(grep -c " OK " "$LOG_ROOT/progress.log"); fail=$(grep -c " FAIL " "$LOG_ROOT/progress.log")
echo "$(date '+%F %T') QUEUE DONE launched=$launched (log totals OK=$ok FAIL=$fail)" >> "$LOG_ROOT/progress.log"
