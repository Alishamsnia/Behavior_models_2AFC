#!/bin/bash
# Stage 1: one (mouse, model[, window set]) per job. Models 3-8 use the shared start pool
# (Phonix/tools/start_pool.py, one start per CPU); D, 1, 2 use the runner (cpus/8 windows x 8 starts).
# Submitted by submit.sh with --export=MOUSE,KEY,RAW[,WSET=k/K] (WSET: split over K jobs). Resumable: complete windows are skipped
# (pool: finished starts are cached in $B/pool_cache and reused).
#SBATCH --account=gts-fnajafi3
#SBATCH --mail-user=alishamsniaaa@gmail.com
#SBATCH --mail-type=END,FAIL
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=%x_%j.log
set -euo pipefail
B=$HOME/scratch/phonix
PY=$HOME/scratch/envs/bayes_v2/bin/python
cd "$B/repo"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
LOCAL_DATA="${TMPDIR:-/tmp}/phonix_${SLURM_JOB_ID}"
mkdir -p "$LOCAL_DATA"; trap 'rm -rf "$LOCAL_DATA"' EXIT
cp -r "$B/data/$RAW" "$LOCAL_DATA/"          # node-local copy: scratch .mat reads were ~4 min
SPLIT=(); [[ -n "${WSET:-}" ]] && SPLIT=(--window-set "$WSET")   # e.g. 3/10: windows 3,13,23,...
RES="$B/results_sliding_window_phonix"
case "$KEY" in
  wsls_history|action_history|dynamic|sensory_action|sensory_wsls|sensory_dynamic)
    # shared start pool: every CPU fits one start; a freed CPU takes the next start of any
    # window; finished starts are cached, so a time-limit kill loses only running starts
    echo "node=$(hostname) cpus=$SLURM_CPUS_PER_TASK pool mouse=$MOUSE key=$KEY set=${WSET:-all} start=$(date)"
    "$PY" -u Phonix/tools/start_pool.py "$MOUSE" "$KEY" --workers "$SLURM_CPUS_PER_TASK" \
      --data-root "$LOCAL_DATA" --results-root "$RES" --cache-dir "$B/pool_cache" "${SPLIT[@]}" ;;
  *)
    W=$(( SLURM_CPUS_PER_TASK / 8 )); (( W >= 1 )) || W=1
    echo "node=$(hostname) cpus=$SLURM_CPUS_PER_TASK window_workers=$W mouse=$MOUSE key=$KEY start=$(date)"
    "$PY" -u Phonix/tools/run_model.py "$MOUSE" "$KEY" --data-root "$LOCAL_DATA" \
      --results-root "$RES" --window-workers "$W" --start-workers 8 "${SPLIT[@]}" ;;
esac
echo "end=$(date)"
