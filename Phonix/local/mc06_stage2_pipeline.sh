#!/usr/bin/env bash
# MC06: wait for models 6 and 7 on Phoenix, then (on this machine) pull, best-NLL force any
# no-winner windows, finalize, check all 7 M5 sources are complete, push them back to
# Phoenix and submit the 8 joint models (9-16) as stage-2 arrays. New file; no code changes.
#   nohup bash Phonix/local/mc06_stage2_pipeline.sh > Phonix/logs/mc06_stage2_pipeline.log 2>&1 &
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
exec 9>Phonix/logs/.mc06_stage2_pipeline.lock
flock -n 9 || { echo "already running"; exit 1; }
RES=results_sliding_window_phonix
ARRAY="${ARRAY:-1-125%25}"; TIME="${TIME:-16:00:00}"; QOS="${QOS:-inferno}"
declare -A STEM=([sensory_action]=M1_action_kernel_v1 [sensory_wsls]=M1_stimulus_kernel_v1)
log() { echo "$(date '+%F %T') $*"; }

log "waiting for MC06 sensory_action and sensory_wsls (4 parts each)"
while :; do
  # A part that ended FAILED only because some windows had no converged start
  # (all 8 starts saved -> no_winner, handled by the best-NLL step) counts as done.
  st=$(ssh -o BatchMode=yes phoenix 'sacct -n -X -S 2026-12-22 -o JobID,JobName%40,State | grep -E "MC06_sensory_(action|wsls)_" | while read id name state; do
      if [[ $state == FAILED ]]; then
        f=$(ls ~/scratch/phonix/logs/${name}_${id}.log 2>/dev/null)
        if [[ -n $f ]] && grep -q "^.* finished $(echo $name | sed s/^phx1_//):" $f \
           && ! grep -E " FAIL " $f | grep -vq "no accepted converged winner"; then state=NOWINNER_OK; fi
      fi; echo "$name $state"; done' 2>/dev/null)
  if [[ -n "$st" ]]; then
    if echo "$st" | grep -qE "FAIL|CANCEL|TIMEOUT|OUT_OF|NODE_FAIL"; then log "PROBLEM on Phoenix:"; echo "$st"; exit 1; fi
    [[ $(echo "$st" | grep -cE "COMPLETED|NOWINNER_OK") -eq 8 ]] && break
  fi
  sleep 300
done
log "both models finished on Phoenix"

for k in sensory_action sensory_wsls; do
  m=${STEM[$k]}
  rsync -a phoenix:scratch/phonix/results_sliding_window_phonix/$m/MC06 $RES/$m/ || { log "pull $k FAILED"; exit 1; }
  log "$k pulled: $(find $RES/$m/MC06 -name window_manifest.json | wc -l) windows"
  nw=$(python Phonix/tools/force_best.py list MC06 $k 2>/dev/null | tr -d '\n')
  if [[ -n "$nw" ]]; then
    log "$k no-winner windows: $nw"
    exec 8>Phonix/logs/.force_best.lock; flock 8   # staging area is shared by all mice
    python Phonix/tools/force_best.py stage MC06 $k > Phonix/logs/mc06_${k}_forced_stage.log 2>&1 || { log "stage FAILED"; exit 1; }
    find Phonix/forced_best_staging/$m/MC06 -name fit_result.json | while read -r f; do
      python Phonix/local/check_forced.py "$f" "$RES/${f#Phonix/forced_best_staging/}" || exit 1
    done || { log "staged winner check FAILED"; exit 1; }
    python Phonix/tools/force_best.py install > Phonix/logs/mc06_${k}_forced_install.log 2>&1 || { log "install FAILED"; exit 1; }
    mkdir -p Phonix/forced_best_installed/MC06_20261223/$m
    mv Phonix/forced_best_staging/$m/MC06 Phonix/forced_best_installed/MC06_20261223/$m/
    flock -u 8
    log "$k forced and installed"
  fi
  python Phonix/tools/run_model.py MC06 $k --finalize --window-workers 1 --start-workers 1 \
    > Phonix/logs/mc06_${k}_finalize.log 2>&1 || { log "$k finalize FAILED"; exit 1; }
  log "$k $(grep sliding_global Phonix/logs/mc06_${k}_finalize.log | tail -1)"
done

bad=""
for k in sensory_donor sensory_action sensory_wsls sensory_dynamic action_history wsls_history dynamic; do
  out=$(python Phonix/tools/force_best.py list MC06 $k 2>&1 | grep -vi warn | tr -d '\n')
  [[ -z "$out" ]] || bad+=" $k:[$out]"
done
[[ -z "$bad" ]] || { log "sources not all complete:$bad"; exit 1; }
log "all 7 sources complete locally"

bash Phonix/cluster/push_results.sh MC06 --go > Phonix/logs/mc06_push_results.log 2>&1 || { log "push FAILED"; exit 1; }
log "sources pushed to Phoenix"
for k in full full_no_internal full_no_short_lapse full_no_long_lapse full_no_action full_no_wsls full_no_dynamic full_no_sensory; do
  bash Phonix/cluster/submit.sh stage2 MC06 $k --array "$ARRAY" --time "$TIME" --qos "$QOS" --go 2>&1 | tail -1
done
log "stage 2 submitted"
