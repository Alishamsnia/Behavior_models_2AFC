#!/usr/bin/env bash
# MC15, models 1-8 (no joint models), on THIS machine with 38 threads.
#   bash Phonix/local/run_mc15_stage1.sh            # run (detached: nohup ... &)
#   tail -f Phonix/logs/mc15_stage1.log             # progress
# Safe to rerun after a stop: finished windows and finished starts are reused.
#  1. models 1 and 2 (minutes): normal runner, 4 windows x 8 starts = 32 threads
#  2. models 3-8: ONE shared start pool, 38 workers (a freed thread takes the next start)
#  3. global figures for 3-8 (every window resume-skips; refuses if any window is missing)
# Results: results_sliding_window_phonix/<model_id>/MC15/
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}
WORKERS=${WORKERS:-38}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
exec 9>Phonix/logs/.mc15_stage1.lock
flock -n 9 || { echo "MC15 stage 1 is already running"; exit 1; }
echo "== $(date) MC15 models 1-8, $WORKERS threads"

for key in sensory_no_internal internal; do
  echo "== $(date) $key"
  $PY -u Phonix/tools/run_model.py MC15 "$key" --window-workers 4 --start-workers 8
done

POOL=(wsls_history action_history dynamic sensory_action sensory_wsls sensory_dynamic)
echo "== $(date) pool: ${POOL[*]}"
$PY -u Phonix/tools/start_pool.py MC15 "${POOL[@]}" --workers "$WORKERS"

for key in "${POOL[@]}"; do
  echo "== $(date) global figures $key"
  $PY -u Phonix/tools/run_model.py MC15 "$key" --finalize --window-workers 1 --start-workers 1
done
echo "== $(date) MC15 models 1-8 done"
