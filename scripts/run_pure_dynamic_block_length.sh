#!/usr/bin/env bash
# Fit Pure_dynamic_block_length_v1 for every subject with the standard
# 32-thread layout used by every other model:
#   4 windows in parallel x 8 starts per window x 1 Torch thread = 32 threads
#   (rolling stage), then 32 one-thread single-session fine-tunes.
# Mouse jobs run ONE AT A TIME: the runner enforces the 32-CPU budget only for
# itself, so running two mice concurrently would use 64 threads.
#
# Workflow: full_session_matched (the runner's default, the workflow every
# comparison result uses). A window whose eight starts do not converge is
# saved as status=no_winner and the run continues with the other windows.
#
# Usage (from anywhere):
#   bash scripts/run_pure_dynamic_block_length.sh                    # all mice, both stages
#   bash scripts/run_pure_dynamic_block_length.sh "MC06 YH24LG"      # selected mice
#   bash scripts/run_pure_dynamic_block_length.sh "MC08" --sliding-only

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

DATA_ROOT="${DATA_ROOT:-/home/ihsan/Desktop/data/Georgia_Tech/2AFC/Data/Behavior}"
PYTHON="${PYTHON:-python}"
MICE="${1:-MC06 MC07 MC08 YH24LG}"
STAGE_ARGS=("${@:2}")

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg

MODEL_ID=Pure_dynamic_block_length_v1

# MC08 uses the base registry; the other mice use their subject overlays.
config_for() {
  case "$1" in
    MC08) echo "config/pure_dynamic_block_length_v1.json" ;;
    *)    echo "config/pure_dynamic_block_length_v1_$(echo "$1" | tr '[:upper:]' '[:lower:]').json" ;;
  esac
}
data_for() {
  case "$1" in
    YH24LG) echo "${DATA_ROOT}/YH24LG" ;;
    *)      echo "${DATA_ROOT}/SCHR_$1" ;;
  esac
}
# YH24LG filenames need the verified filename adapter, which every other model
# gets through extra_tools/run_yh24lg_expanded.py (it installs the adapter at
# import time, so spawned window/start workers inherit it, then calls this
# same runner's main()). The SCHR mice call the runner directly.
entry_for() {
  case "$1" in
    YH24LG) echo "extra_tools/run_yh24lg_expanded.py pure_dynamic" ;;
    *)      echo "scripts/run_pure_dynamic_block_length_sliding_window.py" ;;
  esac
}

for mouse in $MICE; do
  log_dir="results_sliding_window/${MODEL_ID}/${mouse}"
  mkdir -p "$log_dir"
  read -r -a entry <<< "$(entry_for "$mouse")"
  echo "=== fit ${MODEL_ID} ${mouse} $(date '+%F %T') ==="
  "$PYTHON" -u "${entry[@]}" \
    --raw-data-root "$(data_for "$mouse")" \
    --registry "$(config_for "$mouse")" \
    --workflow full_session_matched \
    --sliding-output-dir results_sliding_window \
    --single-output-dir results_single_session \
    --optimizer lbfgs \
    --window-parallel-workers 4 \
    --rolling-workers 8 \
    --rolling-threads-per-worker 1 \
    --single-session-workers 32 \
    --single-session-threads-per-worker 1 \
    --resume \
    "${STAGE_ARGS[@]}" \
    2>&1 | tee -a "${log_dir}/full_run.log"
done
