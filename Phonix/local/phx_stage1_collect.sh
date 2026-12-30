#!/usr/bin/env bash
# Collect one mouse's stage-1 models (donor + models 1-8) from Phoenix as each finishes:
# pull to results_sliding_window_phonix/, best-NLL force any no-winner windows (checked
# against the saved starts, originals kept as *_original_no_winner.json), finalize (global
# figures). When all 7 joint-model sources are complete it pushes them back to Phoenix.
# Joint models are NOT submitted here (separate step). New file; no code changes.
#   MIN_JOBID=17644498 nohup bash Phonix/local/phx_stage1_collect.sh MC07 > Phonix/logs/mc07_collect.log 2>&1 &
# A part that ended FAILED only because some windows had no converged start counts as done.
# Any other failure (TIMEOUT, CANCELLED, real errors) is logged as PROBLEM for that model and
# the model is skipped; the others continue.
set -uo pipefail
MOUSE="$1"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
low=$(echo "$MOUSE" | tr A-Z a-z)
exec 9>"Phonix/logs/.${low}_collect.lock"
flock -n 9 || { echo "already running"; exit 1; }
MIN_JOBID="${MIN_JOBID:?set MIN_JOBID to the first job id of this submission}"
RES=results_sliding_window_phonix
LOGS=Phonix/logs/${low}_collect; mkdir -p "$LOGS"
log() { echo "$(date '+%F %T') $*"; }
model_id() { python -c "import sys; sys.path.insert(0,'Phonix/tools'); from phonix_models import MODELS; print(MODELS['$1'].model_id)"; }
KEYS=(sensory_donor sensory_no_internal internal wsls_history action_history dynamic sensory_action sensory_wsls sensory_dynamic)
SOURCES=(sensory_donor wsls_history action_history dynamic sensory_action sensory_wsls sensory_dynamic)
declare -A DONE=() BAD=()
for k in ${SKIP_KEYS:-}; do DONE[$k]=1; done   # already collected by an earlier run
N=$(python Phonix/tools/run_model.py "$MOUSE" windows)

all_windows_done() {   # second check: the Phoenix logs of every part show all N windows ended
  local k=$1 n
  n=$(ssh -o BatchMode=yes phoenix "cat ~/scratch/phonix/logs/phx1_${MOUSE}_${k}_[0-9]*of[0-9]*_*.log 2>/dev/null | grep -cE ' WINDOW | FAIL .*no accepted converged winner'" 2>/dev/null)
  [[ -z "$n" || "$n" == 0 ]] && return 0   # single-job model (normal runner): job state is enough
  [[ "$n" -ge "$N" ]]
}

job_states() {   # "<key> <state>" for every phx1_MOUSE_* job with id >= MIN_JOBID
  ssh -o BatchMode=yes phoenix "sacct -n -X -S 2026-12-20 -o JobID,JobName%50,State | awk '\$1+0 >= $MIN_JOBID' | grep -E 'phx1_${MOUSE}_'" 2>/dev/null |
  while read -r id name state; do
    [[ " ${IGNORE_JOBIDS:-} " == *" $id "* ]] && continue   # superseded by a resubmitted part
    key=$(echo "$name" | sed -E "s/^phx1_${MOUSE}_//; s/_[0-9]+of[0-9]+\$//")
    if [[ $state == FAILED ]]; then
      ok=$(ssh -n -o BatchMode=yes phoenix "f=~/scratch/phonix/logs/${name}_${id}.log; grep -q ' finished ' \$f && ! grep -E ' FAIL ' \$f | grep -vq 'no accepted converged winner' && echo yes" 2>/dev/null)
      [[ $ok == yes ]] && state=NOWINNER_OK
    fi
    echo "$key $state"
  done
}

collect() {   # pull, force, finalize one model
  local k=$1 m; m=$(model_id "$k")
  rsync -a "phoenix:scratch/phonix/$RES/$m/$MOUSE" "$RES/$m/" || { log "pull $k FAILED"; return 1; }
  log "$k pulled: $(find "$RES/$m/$MOUSE" -maxdepth 3 -name window_manifest.json | wc -l) windows with a manifest"
  local nw; nw=$(python Phonix/tools/force_best.py list "$MOUSE" "$k" 2>/dev/null | tr -d '\n')
  if [[ -n "$nw" ]]; then
    log "$k no-winner windows: $nw"
    (
      flock 8   # one staging area is shared by all mice
      python Phonix/tools/force_best.py stage "$MOUSE" "$k" > "$LOGS/${k}_forced_stage.log" 2>&1 || exit 1
      find "Phonix/forced_best_staging/$m/$MOUSE" -name fit_result.json | while read -r f; do
        python Phonix/local/check_forced.py "$f" "$RES/${f#Phonix/forced_best_staging/}" || exit 1
      done || exit 1
      python Phonix/tools/force_best.py install > "$LOGS/${k}_forced_install.log" 2>&1 || exit 1
      mkdir -p "Phonix/forced_best_installed/$MOUSE/$m"
      mv "Phonix/forced_best_staging/$m/$MOUSE" "Phonix/forced_best_installed/$MOUSE/$m/"
    ) 8>Phonix/logs/.force_best.lock || { log "$k forcing FAILED"; return 1; }
    log "$k forced and installed"
  fi
  python Phonix/tools/run_model.py "$MOUSE" "$k" --finalize --window-workers 1 --start-workers 1 \
    > "$LOGS/${k}_finalize.log" 2>&1 || { log "$k finalize FAILED (see $LOGS/${k}_finalize.log)"; return 1; }
  log "$k $(grep -hE 'sliding_global|verify=' "$LOGS/${k}_finalize.log" | tail -2 | tr '\n' ' ')"
}

log "$MOUSE: collecting stage-1 models from Phoenix (jobs >= $MIN_JOBID)"
while (( ${#DONE[@]} + ${#BAD[@]} < ${#KEYS[@]} )); do
  st=$(job_states)
  if [[ -n "$st" ]]; then
    for k in "${KEYS[@]}"; do
      [[ -n "${DONE[$k]:-}" || -n "${BAD[$k]:-}" ]] && continue
      s=$(echo "$st" | awk -v k="$k" '$1==k {print $2}')
      [[ -z "$s" ]] && continue
      if grep -qE "^(FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL)" <<< "$s"; then
        BAD[$k]=1; log "PROBLEM $k on Phoenix: $(echo $s | tr '\n' ' ')"; continue
      fi
      grep -qvE "^(COMPLETED|NOWINNER_OK)$" <<< "$s" && continue   # still running / pending
      all_windows_done "$k" || { log "$k: job states say done but logs do not show all $N windows yet; waiting"; continue; }
      if collect "$k"; then DONE[$k]=1; else BAD[$k]=1; fi
    done
  fi
  (( ${#DONE[@]} + ${#BAD[@]} < ${#KEYS[@]} )) && sleep 300
done
(( ${#BAD[@]} == 0 )) || { log "STOPPED: problems with: ${!BAD[*]}"; exit 1; }

bad=""
for k in "${SOURCES[@]}"; do
  out=$(python Phonix/tools/force_best.py list "$MOUSE" "$k" 2>&1 | grep -vi warn | tr -d '\n')
  [[ -z "$out" ]] || bad+=" $k:[$out]"
done
[[ -z "$bad" ]] || { log "STOPPED: sources not complete:$bad"; exit 1; }
log "all 9 stage-1 models collected; all 7 joint-model sources complete"
bash Phonix/cluster/push_results.sh "$MOUSE" --go > "$LOGS/push_results.log" 2>&1 || { log "push FAILED"; exit 1; }
log "sources pushed to Phoenix (ready for joint models)"
log "done"
