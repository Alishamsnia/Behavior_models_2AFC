#!/usr/bin/env bash
# Repair + verify after the 2026-11-17 duplicate-launch incident.
#   1. wait for the original (pre-lock) launcher to finish;
#   2. refit from scratch (--overwrite) every window that was being written
#      while the duplicate was alive (suspects file);
#   3. verify all 256 windows with --resume (runner's manifest/fingerprint/
#      sha256 check); any window that fails is refit with --overwrite and
#      verified again (up to 2 rounds).
# Exit 0 only if the final verification pass has 256 OK and 0 FAIL.
#
#   nohup bash scripts/repair_m5_dynamic_pair.sh > logs/m5_dynamic_pair/repair.log 2>&1 &
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
LOG_ROOT=logs/m5_dynamic_pair
SUSPECTS="$LOG_ROOT/suspects_duplicate_20261117.txt"
LAUNCH=scripts/run_m5_dynamic_pair_all_mice.sh

echo "$(date '+%F %T') waiting for running launcher(s) to finish..."
while pgrep -f "bash $LAUNCH" > /dev/null || pgrep -f "import run_m5_joint_dynamic_(action_hist|wslsHist)_sliding" > /dev/null; do
  sleep 120
done
echo "$(date '+%F %T') no M5 dynamic-pair jobs running; starting repair"

if [[ -s "$SUSPECTS" ]]; then
  echo "--- refitting $(wc -l < "$SUSPECTS") suspect windows from scratch"
  MODE=overwrite ONLY="$SUSPECTS" PASS=repair_suspects bash "$LAUNCH"
fi

for round in 1 2 3; do
  echo "--- verification round $round (all 256, --resume)"
  if MODE=resume PASS="verify_$round" bash "$LAUNCH"; then
    n=$(grep -c ' OK ' "$LOG_ROOT/progress_verify_$round.log")
    if [[ "$n" -eq 256 ]]; then
      echo "$(date '+%F %T') ALL 256 WINDOWS VERIFIED COMPLETE."
      exit 0
    fi
    echo "unexpected OK count $n (expected 256)"; exit 1
  fi
  (( round == 3 )) && break
  echo "--- refitting $(wc -l < "$LOG_ROOT/failed_verify_$round.txt") failed windows with --overwrite"
  MODE=overwrite ONLY="$LOG_ROOT/failed_verify_$round.txt" PASS="refit_$round" bash "$LAUNCH"
done
echo "$(date '+%F %T') STILL FAILING after repairs — see $LOG_ROOT/failed_verify_3.txt and window logs."
exit 1
