#!/usr/bin/env bash
# Finish a local mouse whose stage-1 pool is still running, then run its JOINT models on
# Phoenix instead of locally. Same steps as run_mouse_local_v2.sh from the best-NLL step on
# (lines copied unchanged); only stage 2 differs: push sources, submit with the feeder
# (inferno, 16 h, main account, same as MC08), copy back. New file; no code changes.
#   nohup setsid bash Phonix/local/run_mouse_after_pool_phx.sh YH24LG > Phonix/logs/yh24lg_after_pool.log 2>&1 &
# Waits on the local-run lock, which the still-running pool process holds.
set -uo pipefail
MOUSE="$1"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
low=$(echo "$MOUSE" | tr A-Z a-z)
LOGS=Phonix/logs/${low}_local
exec 9>"Phonix/logs/.${low}_local.lock"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
RES=results_sliding_window_phonix
log() { echo "== $(date '+%F %T') $*"; }
die() { log "STOPPED: $*"; exit 1; }
N=$(python Phonix/tools/run_model.py "$MOUSE" windows)
log "$MOUSE: waiting for the stage-1 pool to end"
flock 9
grep -qE " finished " "$LOGS/pool.log" || die "pool ended without its 'finished' line (see $LOGS/pool.log)"
other=$(grep -E " FAIL " "$LOGS/pool.log" | grep -v "no accepted converged winner")
[[ -z "$other" ]] || die "pool failed (see $LOGS/pool.log)"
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

log "pushing sources to Phoenix"
bash Phonix/cluster/push_results.sh "$MOUSE" --go > "$LOGS/push_results.log" 2>&1 || die "push failed (see $LOGS/push_results.log)"
log "sources pushed; submitting the 8 joint models on Phoenix"
bash Phonix/local/phx_stage2_feeder.sh "$MOUSE" full_no_long_lapse full_no_short_lapse full full_no_internal \
  full_no_action full_no_wsls full_no_dynamic full_no_sensory > "Phonix/logs/${low}_stage2_feeder.log" 2>&1 \
  || die "feeder failed (see Phonix/logs/${low}_stage2_feeder.log)"
log "all 8 submitted; waiting to copy them back"
bash Phonix/local/phx_pull_joint.sh "$MOUSE" > "Phonix/logs/${low}_pull_joint.log" 2>&1 || die "copy-back failed"
tail -9 "Phonix/logs/${low}_pull_joint.log"
log "$MOUSE finished"
