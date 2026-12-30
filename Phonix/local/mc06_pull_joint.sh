#!/usr/bin/env bash
# Waits for all MC06 joint-model tasks on Phoenix, then copies the 8 M5 result folders for
# MC06 back to results_sliding_window_phonix/ and reports per-model window completeness.
cd "$(dirname "$0")/../.."
log() { echo "$(date '+%F %T') $*"; }
MODELS="M5_joint_dynamic_wslsHist_action_hist M5_pure_joint_dynamic_wslsHist_action_hist M5_joint_dynamic_wslsHist M5_joint_dynamic_action_hist M5_joint_wslsHist_action_hist M5_joint_dynamic_wslsHist_action_hist_kappa_fixed_1 M5_joint_dynamic_wslsHist_action_hist_no_short_lapse M5_joint_dynamic_wslsHist_action_hist_no_long_lapse"
while :; do
  q=$(ssh -o BatchMode=yes phoenix 'squeue -u $USER -h -o %j | grep -c phx2_MC06; true' 2>/dev/null) || { sleep 300; continue; }
  [[ -n "$q" && "$q" == 0 ]] && break; sleep 300
done
log "all MC06 joint tasks ended; states:"
ssh -o BatchMode=yes phoenix 'sacct -n -X -S 2026-12-24T13:00 -o JobName%40,State | grep phx2_MC06 | sort | uniq -c'
for m in $MODELS; do
  mkdir -p results_sliding_window_phonix/$m
  rsync -a phoenix:scratch/phonix/results_sliding_window_phonix/$m/MC06 results_sliding_window_phonix/$m/ || { log "pull $m FAILED"; exit 1; }
  n=$(grep -l '"status": "complete"' results_sliding_window_phonix/$m/MC06/full_session_matched_v1/window_*/window_manifest.json 2>/dev/null | wc -l)
  log "$m: $n/125 complete windows"
done
log "pull done"
