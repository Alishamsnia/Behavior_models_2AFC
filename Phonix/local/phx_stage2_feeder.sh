#!/usr/bin/env bash
# Submits one mouse's joint models (stage 2) on Phoenix as room allows under the per-user
# queue limit (inferno MaxSubmitPU=500; every array task counts). Same settings as MC06:
# inferno, 16 h, 1 CPU per window, up to 40 windows of a model at a time. A refused submit
# is retried every 10 min. Generic version of mc06_stage2_feeder.sh. New file.
#   nohup bash Phonix/local/phx_stage2_feeder.sh MC07 key1 key2 ... > Phonix/logs/mc07_stage2_feeder.log 2>&1 &
cd "$(dirname "$0")/../.."
MOUSE="$1"; shift
low=$(echo "$MOUSE" | tr A-Z a-z)
exec 9>"Phonix/logs/.${low}_stage2_feeder.lock"; flock -n 9 || { echo "already running"; exit 1; }
N=$(python Phonix/tools/run_model.py "$MOUSE" windows)
log() { echo "$(date '+%F %T') $*"; }
log "$MOUSE: $N windows per joint model; keys: $*"
for k in "$@"; do
  while :; do
    n=$(ssh -o BatchMode=yes phoenix 'squeue -u $USER -h -r | wc -l' 2>/dev/null)
    if [[ -n "$n" ]] && (( n + N < 500 )); then
      out=$(bash Phonix/cluster/submit.sh stage2 "$MOUSE" "$k" --array "1-$N%40" --time 16:00:00 --qos inferno --go 2>&1)
      if grep -q "Submitted batch job" <<< "$out"; then log "submitted $k: $(grep -o 'job [0-9]*' <<< "$out")"; break; fi
      log "submit $k refused (queued=$n): $(tail -1 <<< "$out")"
    fi
    sleep 600 9>&-
  done
done
log "all submitted"
