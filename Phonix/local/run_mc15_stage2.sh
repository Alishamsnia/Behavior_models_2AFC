#!/usr/bin/env bash
# MC15 stage 2 on this machine (new file; changes no existing code).
#   1. donor M0_sensory_v1 (sensory + internal bias), 4 windows x 8 starts at a time,
#      then best-NLL forcing for any no-winner donor window (same tool as stage 1).
#   2. joint models 9-16: 8 models x 9 windows = 72 single-core window fits,
#      WORKERS (default 38) at a time, slowest models first. Same one-window-per-process
#      approach as scripts/run_m5_queue.sh. A complete window is skipped.
#   nohup bash Phonix/local/run_mc15_stage2.sh > Phonix/logs/mc15_stage2.log 2>&1 &
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
WORKERS="${WORKERS:-38}"
LOGS=Phonix/logs/mc15_stage2
mkdir -p "$LOGS"
exec 9>Phonix/logs/.mc15_stage2.lock
flock -n 9 || { echo "another run_mc15_stage2.sh is running"; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
RES=results_sliding_window_phonix

echo "== $(date) donor sensory_donor (M0_sensory_v1)"
python Phonix/tools/run_model.py MC15 sensory_donor --window-workers 4 --start-workers 8 \
  > "$LOGS/donor.log" 2>&1 || { echo "donor FAILED (see $LOGS/donor.log)"; exit 1; }
grep sliding_global "$LOGS/donor.log" | tail -1
NW=$(python Phonix/tools/force_best.py list MC15 sensory_donor 2>/dev/null | tr -d '\n')
if [[ -n "$NW" ]]; then
  echo "donor no-winner windows: $NW -> best-NLL forcing"
  python Phonix/tools/force_best.py stage MC15 sensory_donor > "$LOGS/donor_forced_stage.log" 2>&1 \
    && python Phonix/tools/force_best.py install > "$LOGS/donor_forced_install.log" 2>&1 \
    || { echo "donor forcing FAILED"; exit 1; }
  python Phonix/tools/run_model.py MC15 sensory_donor --finalize --window-workers 1 --start-workers 1 \
    > "$LOGS/donor_finalize.log" 2>&1
fi
left=$(python Phonix/tools/force_best.py list MC15 sensory_donor 2>&1 | tr -d '\n')
[[ -z "$left" ]] || { echo "donor still incomplete: $left"; exit 1; }
echo "donor complete: $(find $RES/M0_sensory_v1/MC15 -name window_manifest.json | wc -l) windows"

echo "== $(date) joint models, $WORKERS workers"
KEYS=(full full_no_internal full_no_short_lapse full_no_long_lapse full_no_action full_no_wsls full_no_dynamic full_no_sensory)
for k in "${KEYS[@]}"; do for w in $(seq 1 9); do echo "$k $w"; done; done |
xargs -P "$WORKERS" -L 1 bash -c '
  k=$0; w=$1; log='"$LOGS"'/${k}_w$(printf %03d $w).log
  echo "$(date "+%F %T") start  $k w$w"
  if python Phonix/tools/run_model.py MC15 "$k" --window-id "$w" > "$log" 2>&1; then
    echo "$(date "+%F %T") done   $k w$w"
  else
    echo "$(date "+%F %T") FAILED $k w$w (see $log)"
  fi'
echo "== $(date) finished"
