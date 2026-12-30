#!/usr/bin/env bash
# M0_sensory_v1_kappa_fixed_1 for several mice in ONE pool of single-core start fits.
#
#   bash scripts/run_m0_sensory_kappa_fixed_1_flat_pool.sh                 # all six mice
#   bash scripts/run_m0_sensory_kappa_fixed_1_flat_pool.sh MC16 MC17       # chosen mice
#
# 1) WORKERS (default 36) cores each fit one start of one window. A free core
#    takes the next start of any window of any listed mouse. A window is
#    finalized (winner, fit_result.json, predictions, figures, manifest) as
#    soon as its 8 starts exist.
# 2) Then, per mouse, the normal launcher runs once. Every window resume-skips,
#    it writes the global figures, and it fine-tunes each session with WORKERS
#    processes (set SLIDING_ONLY=1 to skip fine-tuning).
# 3) Finally every saved fit is checked for kappa == 1.
# Resumable: rerun the same command after a stop. Stop: Ctrl-C or
#   pkill -f flat_pool_m0_kappa_fixed.py   (workers exit with the parent).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
MICE=("$@"); [[ ${#MICE[@]} -gt 0 ]] || MICE=(MC06 MC07 MC08 MC16 MC17 YH24LG)
WORKERS="${WORKERS:-36}"
PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
mkdir -p logs/flat_pool_m0_kappa_fixed logs/m0_kappa_fixed_1
LOG="logs/flat_pool_m0_kappa_fixed/pool_$(date +%Y%m%d_%H%M%S).log"
echo "Log: $LOG  mice: ${MICE[*]}  workers: $WORKERS"

# Same per-mouse locks as run_m0_sensory_kappa_fixed_1.sh: no double launches.
LOCK_FDS=()
for mouse in "${MICE[@]}"; do
  exec {fd}>"logs/m0_kappa_fixed_1/.lock_$mouse"
  flock -n "$fd" || { echo "M0 kappa-fixed is already running for $mouse. Stop it first." >&2; exit 3; }
  LOCK_FDS+=("$fd")
done

set +e
"$PYTHON" -u extra_tools/flat_pool_m0_kappa_fixed.py --workers "$WORKERS" "${MICE[@]}" 2>&1 | tee -a "$LOG"
STATUS=${PIPESTATUS[0]}
set -e
for fd in "${LOCK_FDS[@]}"; do exec {fd}>&-; done
if [[ $STATUS -ne 0 ]]; then
  echo "Pool exited with $STATUS (see FAIL lines in $LOG); rerun the same command to resume." | tee -a "$LOG"
  exit "$STATUS"
fi

MODE=--with-single-session; [[ "${SLIDING_ONLY:-0}" == 1 ]] && MODE=--sliding-only
for mouse in "${MICE[@]}"; do
  echo "===== $(date '+%F %T') $mouse: global figures + $MODE (windows should resume-skip) =====" | tee -a "$LOG"
  OUT="$(mktemp)"
  SINGLE_WORKERS="$WORKERS" bash scripts/run_m0_sensory_kappa_fixed_1.sh "$mouse" "$MODE" 2>&1 \
    | tee "$OUT" | grep -v -E "status=resume_skip|^session=" | tee -a "$LOG" || true
  grep -q "starts=8" "$OUT" && echo "WARNING: $mouse refitted a window in the normal pass; check $LOG" | tee -a "$LOG"
  echo "$mouse: $(grep -c 'window=.*status=resume_skip' "$OUT") windows resume-skipped" | tee -a "$LOG"
  rm -f "$OUT"
done
"$PYTHON" scripts/run_m0_sensory_kappa_fixed_1_sliding_window.py verify 2>&1 | tee -a "$LOG"
