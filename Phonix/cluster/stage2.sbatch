#!/bin/bash
# Stage 2: one M5 window per array task (1 core). Submitted by submit.sh with
# --export=MOUSE,KEY,RAW,MODEL_ID --array=<windows>. A complete window is skipped; a
# window folder left incomplete by an earlier killed task is refitted with --overwrite
# (M5 cannot continue mid-fit), otherwise --resume.
#SBATCH --account=gts-fnajafi3
#SBATCH --mail-user=alishamsniaaa@gmail.com
#SBATCH --mail-type=END,FAIL
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=%x_%A_%a.log
set -euo pipefail
B=$HOME/scratch/phonix
PY=$HOME/scratch/envs/bayes_v2/bin/python
cd "$B/repo"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
W=$SLURM_ARRAY_TASK_ID
DIR=$(ls -d "$B/results_sliding_window_phonix/$MODEL_ID/$MOUSE/full_session_matched_v1/window_$(printf %03d "$W")_"* 2>/dev/null | head -1 || true)
FLAG=--resume
if [[ -n "$DIR" ]]; then
  if grep -q '"status": "complete"' "$DIR/window_manifest.json" 2>/dev/null; then
    echo "window $W already complete: $DIR"; exit 0
  fi
  FLAG=--overwrite
fi
echo "node=$(hostname) mouse=$MOUSE key=$KEY window=$W flag=$FLAG start=$(date)"
EXTRA=(); [[ "$FLAG" == --overwrite ]] && EXTRA=(--overwrite)
"$PY" -u Phonix/tools/run_model.py "$MOUSE" "$KEY" --data-root "$B/data" \
  --results-root "$B/results_sliding_window_phonix" --window-id "$W" "${EXTRA[@]}"
echo "end=$(date)"
