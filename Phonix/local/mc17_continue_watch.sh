#!/usr/bin/env bash
# Waits for the running run_mouse_local.sh MC17 (pid given) to exit. If it stopped only
# because the pool had no-winner windows, continues with run_mouse_local_v2.sh MC17
# (finished windows and cached starts are reused, so nothing is refitted).
cd "$(dirname "$0")/../.."
P="$1"
while kill -0 "$P" 2>/dev/null; do sleep 120; done
last=$(grep "==" Phonix/logs/mc17_local.log | tail -1)
echo "$(date '+%F %T') MC17 script ended: $last"
if [[ "$last" == *"STOPPED: pool failed"* ]]; then
  other=$(grep -E " FAIL " Phonix/logs/mc17_local/pool.log | grep -v "no accepted converged winner")
  if [[ -z "$other" ]]; then
    echo "$(date '+%F %T') only no-winner failures; continuing with run_mouse_local_v2.sh"
    exec bash Phonix/local/run_mouse_local_v2.sh MC17 >> Phonix/logs/mc17_local.log 2>&1
  fi
  echo "other pool failures, not continuing"
fi
