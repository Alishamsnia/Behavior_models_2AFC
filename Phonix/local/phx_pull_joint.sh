#!/usr/bin/env bash
# Waits until no joint-model (phx2_<MOUSE>_*) tasks remain on Phoenix, then copies the 8
# joint-model result folders for MOUSE to results_sliding_window_phonix/ and reports
# per-model window completeness. Generic version of mc06_pull_joint.sh. New file.
#   nohup bash Phonix/local/phx_pull_joint.sh MC07 > Phonix/logs/mc07_pull_joint.log 2>&1 &
cd "$(dirname "$0")/../.."
MOUSE="$1"
N=$(python Phonix/tools/run_model.py "$MOUSE" windows)
log() { echo "$(date '+%F %T') $*"; }
MODELS="M5_joint_dynamic_wslsHist_action_hist M5_pure_joint_dynamic_wslsHist_action_hist M5_joint_dynamic_wslsHist M5_joint_dynamic_action_hist M5_joint_wslsHist_action_hist M5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1 M5_joint_dynamic_wslsHist_action_hist_no_short_lapse M5_joint_dynamic_wslsHist_action_hist_no_long_lapse"
zero=0   # queue must read empty twice in a row, 5 min apart, and squeue itself must succeed
while :; do
  q=$(ssh -o BatchMode=yes phoenix "out=\$(squeue -u \$USER -h -o %j) || exit 1; grep -c phx2_${MOUSE}_ <<< \"\$out\"; true" 2>/dev/null) || { zero=0; sleep 300; continue; }
  if [[ "$q" == 0 ]]; then zero=$((zero+1)); else zero=0; fi
  (( zero >= 2 )) && break; sleep 300
done
log "all $MOUSE joint tasks ended; states:"
ssh -o BatchMode=yes phoenix "sacct -n -X -S 2026-12-26 -o JobName%50,State | grep phx2_${MOUSE}_ | sort | uniq -c"
for m in $MODELS; do
  mkdir -p results_sliding_window_phonix/$m
  rsync -a phoenix:scratch/phonix/results_sliding_window_phonix/$m/$MOUSE results_sliding_window_phonix/$m/ || { log "pull $m FAILED"; exit 1; }
  n=$(grep -l '"status": "complete"' results_sliding_window_phonix/$m/$MOUSE/full_session_matched_v1/window_*/window_manifest.json 2>/dev/null | wc -l)
  log "$m: $n/$N complete windows"
done
log "pull done"
