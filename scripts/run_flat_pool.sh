#!/usr/bin/env bash
# One shared pool of single-core start fits across several models (MC16/MC17).
#
#   bash scripts/run_flat_pool.sh MC16 m1_stimulus_kernel m1_action_kernel m2_static \
#        m2_dynamic m2_previous_wsls_bias m2_previous_action_bias
#
# WORKERS (default 36) cores each fit one start of one window at a time; when a
# start finishes the core takes the next start of any window of any listed
# model, so no core waits for a slow start. A window is finalized (winner,
# fit_result.json, predictions, figures, manifest) as soon as its 8 starts exist.
# Resumable: complete windows are skipped, finished starts are reused, so after
# a stop just run the same command again.
# Afterwards each model's normal launcher runs once: every window resume-skips
# and it writes the global figures.
# Stop: Ctrl-C, or  pkill -f flat_start_pool.py  (workers exit with the parent).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
[[ $# -ge 2 ]] || { echo "Usage: $0 MC16|MC17 KEY [KEY ...]" >&2; exit 2; }
MOUSE="$1"; shift; KEYS=("$@")
WORKERS="${WORKERS:-36}"
PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
mkdir -p logs/flat_start_pool logs/mc16_mc17
for key in "${KEYS[@]}"; do
  [[ -f "scripts/run_${MOUSE,,}_${key}.sh" ]] || { echo "No launcher scripts/run_${MOUSE,,}_${key}.sh" >&2; exit 2; }
done
LOG="logs/flat_start_pool/${MOUSE}_$(date +%Y%m%d_%H%M%S).log"
echo "Log: $LOG"

# Same lock files as the normal launchers: refuse to start if any of these
# models is already running for this mouse (old 4x8 job or a second copy).
LOCK_FDS=()
for key in "${KEYS[@]}"; do
  exec {fd}>"logs/mc16_mc17/.lock_${key}_${MOUSE}"
  if ! flock -n "$fd"; then
    echo "$key is already running for $MOUSE (logs/mc16_mc17/.lock_${key}_${MOUSE}). Stop it first." >&2
    exit 3
  fi
  LOCK_FDS+=("$fd")
done

set +e
"$PYTHON" -u extra_tools/flat_start_pool.py "$MOUSE" --workers "$WORKERS" "${KEYS[@]}" 2>&1 | tee -a "$LOG"
STATUS=${PIPESTATUS[0]}
set -e
for fd in "${LOCK_FDS[@]}"; do exec {fd}>&-; done
if [[ $STATUS -ne 0 ]]; then
  echo "flat_start_pool exited with $STATUS (see FAIL lines in $LOG); rerun the same command to resume." | tee -a "$LOG"
  exit "$STATUS"
fi

for key in "${KEYS[@]}"; do
  echo "===== $(date '+%F %T') global pass: $key (every window should resume-skip) =====" | tee -a "$LOG"
  OUT="$(mktemp)"
  bash "scripts/run_${MOUSE,,}_${key}.sh" --sliding-only 2>&1 | tee "$OUT" | grep -v "status=resume_skip" | tee -a "$LOG" || true
  if grep -q "starts=8" "$OUT"; then
    echo "WARNING: $key refitted a window in the normal 4x8 pass; check $LOG" | tee -a "$LOG"
  fi
  echo "$key: $(grep -c 'status=resume_skip' "$OUT") windows resume-skipped" | tee -a "$LOG"
  rm -f "$OUT"
done
