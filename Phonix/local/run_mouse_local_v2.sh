#!/usr/bin/env bash
# One mouse, all 17 models, on THIS machine (same steps as MC15). New file; no code changes.
# v2: same as run_mouse_local.sh, except no-winner windows in the pool do not stop the run.
#   nohup bash Phonix/local/run_mouse_local.sh MC17 > Phonix/logs/mc17_local.log 2>&1 &
# Steps (safe to rerun: finished windows/starts are reused, complete M5 windows skipped):
#  1. stage 1: models 1, 2 and the donor (normal runner, 4 windows x 8 starts), then
#     models 3-8 in ONE shared start pool with WORKERS threads
#  2. best-NLL forcing of every no-winner window of the 7 M5 sources (lowest training NLL,
#     checked before install, originals kept as *_original_no_winner.json)
#  3. global figures for 3-8 and the donor; check all 7 sources complete
#  4. stage 2: joint models 9-16, one single-core process per window, WORKERS at a time
# Results: results_sliding_window_phonix/<model_id>/<MOUSE>/
set -uo pipefail
MOUSE="$1"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
WORKERS="${WORKERS:-38}"
low=$(echo "$MOUSE" | tr A-Z a-z)
LOGS=Phonix/logs/${low}_local
mkdir -p "$LOGS"
exec 9>"Phonix/logs/.${low}_local.lock"
flock -n 9 || { echo "$MOUSE local run already running"; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
RES=results_sliding_window_phonix
log() { echo "== $(date '+%F %T') $*"; }
die() { log "STOPPED: $*"; exit 1; }
N=$(python Phonix/tools/run_model.py "$MOUSE" windows)
log "$MOUSE: $N windows per model, $WORKERS threads"

for key in sensory_no_internal internal sensory_donor; do
  log "stage 1 $key"
  python -u Phonix/tools/run_model.py "$MOUSE" "$key" --window-workers 4 --start-workers 8 \
    > "$LOGS/${key}.log" 2>&1 || die "$key failed (see $LOGS/${key}.log)"
  grep -hE "sliding_global|verify=" "$LOGS/${key}.log" | tail -2
done

POOL=(wsls_history action_history dynamic sensory_action sensory_wsls sensory_dynamic)
log "stage 1 pool: ${POOL[*]}"
python -u Phonix/tools/start_pool.py "$MOUSE" "${POOL[@]}" --workers "$WORKERS" \
  > "$LOGS/pool.log" 2>&1 || {
  # Windows whose 8 starts all failed convergence are saved as no_winner and handled by
  # the best-NLL step below; any other pool failure stops the run.
  other=$(grep -E " FAIL " "$LOGS/pool.log" | grep -v "no accepted converged winner")
  [[ -z "$other" ]] || die "pool failed (see $LOGS/pool.log)"
  log "pool: $(grep -cE ' FAIL ' "$LOGS/pool.log") no-winner window(s), going to best-NLL step"
}
grep -E "finished" "$LOGS/pool.log" | tail -1

SOURCES=(sensory_donor wsls_history action_history dynamic sensory_action sensory_wsls sensory_dynamic)
for key in "${SOURCES[@]}"; do
  nw=$(python Phonix/tools/force_best.py list "$MOUSE" "$key" 2>/dev/null | tr -d '\n')
  [[ -z "$nw" ]] && continue
  log "best-NLL forcing $key windows: $nw"
  (
    flock 8   # one staging area is shared by all mice: never stage/install two at once
    python Phonix/tools/force_best.py stage "$MOUSE" "$key" > "$LOGS/${key}_forced_stage.log" 2>&1 || exit 1
    m=$(python -c "import sys; sys.path.insert(0,'Phonix/tools'); from phonix_models import MODELS; print(MODELS['$key'].model_id)")
    find "Phonix/forced_best_staging/$m/$MOUSE" -name fit_result.json | while read -r f; do
      python Phonix/local/check_forced.py "$f" "$RES/${f#Phonix/forced_best_staging/}" || exit 1
    done || exit 1
    python Phonix/tools/force_best.py install > "$LOGS/${key}_forced_install.log" 2>&1 || exit 1
    mkdir -p "Phonix/forced_best_installed/${MOUSE}/$m"
    mv "Phonix/forced_best_staging/$m/$MOUSE" "Phonix/forced_best_installed/${MOUSE}/$m/"
  ) 8>Phonix/logs/.force_best.lock || die "forcing $key failed"
done

for key in "${SOURCES[@]}"; do
  python Phonix/tools/run_model.py "$MOUSE" "$key" --finalize --window-workers 1 --start-workers 1 \
    > "$LOGS/${key}_finalize.log" 2>&1 || die "$key finalize failed"
  echo "$key $(grep sliding_global "$LOGS/${key}_finalize.log" | tail -1)"
done
bad=""
for key in "${SOURCES[@]}"; do
  out=$(python Phonix/tools/force_best.py list "$MOUSE" "$key" 2>&1 | grep -vi warn | tr -d '\n')
  [[ -z "$out" ]] || bad+=" $key:[$out]"
done
[[ -z "$bad" ]] || die "sources not complete:$bad"
log "all 7 joint-model sources complete"

log "stage 2: 8 joint models x $N windows, $WORKERS at a time"
KEYS=(full full_no_internal full_no_short_lapse full_no_long_lapse full_no_action full_no_wsls full_no_dynamic full_no_sensory)
for k in "${KEYS[@]}"; do for w in $(seq 1 "$N"); do echo "$k $w"; done; done |
xargs -P "$WORKERS" -L 1 bash -c '
  k=$0; w=$1; log='"$LOGS"'/${k}_w$(printf %03d $w).log
  echo "$(date "+%F %T") start  $k w$w"
  if python Phonix/tools/run_model.py '"$MOUSE"' "$k" --window-id "$w" > "$log" 2>&1; then
    echo "$(date "+%F %T") done   $k w$w"
  else
    echo "$(date "+%F %T") FAILED $k w$w (see $log)"
  fi'
log "$MOUSE finished"
