#!/usr/bin/env bash
# Submits the MC06 joint models that did not fit under Phoenix's per-user queue limit
# (inferno MaxSubmitPU=500; every array task counts). Each array (125 tasks) is submitted
# when there is room; a refused submit is retried every 10 min. Same settings as the
# pipeline (16 h, inferno, 1 CPU per window), up to 40 windows of a model at a time.
cd "$(dirname "$0")/../.."
exec 9>Phonix/logs/.mc06_stage2_feeder.lock; flock -n 9 || { echo "already running"; exit 1; }
log() { echo "$(date '+%F %T') $*"; }
for k in "$@"; do
  while :; do
    n=$(ssh -o BatchMode=yes phoenix 'squeue -u $USER -h -r | wc -l' 2>/dev/null)
    if [[ -n "$n" ]] && (( n + 125 < 500 )); then
      out=$(bash Phonix/cluster/submit.sh stage2 MC06 "$k" --array 1-125%40 --time 16:00:00 --qos inferno --go 2>&1)
      if echo "$out" | grep -q "Submitted batch job"; then log "submitted $k: $(echo "$out" | grep -o 'job [0-9]*')"; break; fi
      log "submit $k refused (queued=$n): $(echo "$out" | tail -1)"
    fi
    sleep 600 9>&-
  done
done
log "all submitted"
