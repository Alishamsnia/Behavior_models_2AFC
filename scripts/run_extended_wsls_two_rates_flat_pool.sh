#!/usr/bin/env bash
# One shared queue: eight independent starts per sliding window, one core per task.
# WORKERS=36 bash scripts/run_extended_wsls_two_rates_flat_pool.sh MC16
# --plan-only: prepare/cache tasks without fitting. --check-only: read-only data audit.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
[[ $# -ge 1 && $# -le 2 ]] || { echo "Usage: $0 MC06|MC07|MC08|MC16|MC17|YH24LG [--check-only|--plan-only]" >&2; exit 2; }
MOUSE="$1"; MODE="${2:-run}"
case "$MOUSE" in MC06|MC07|MC08|MC16|MC17|YH24LG) ;; *) echo "Unknown subject: $MOUSE" >&2; exit 2 ;; esac
case "$MODE" in run|--plan-only|--check-only) ;; *) echo "Unknown mode: $MODE" >&2; exit 2 ;; esac
PYTHON="${PYTHON:-python}"
WORKERS="${WORKERS:-36}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export TWO_RATE_WSLS_POOL_WORKERS="$WORKERS"
if [[ "$MODE" == --check-only ]]; then
  exec "$PYTHON" -u extra_tools/run_two_rate_wsls.py "$MOUSE" --check-only
fi
mkdir -p logs/flat_start_pool_two_rate_wsls
exec 9>"logs/flat_start_pool_two_rate_wsls/.lock_${MOUSE}"
flock -n 9 || { echo "Two-rate WSLS already running for $MOUSE" >&2; exit 3; }
LOG="logs/flat_start_pool_two_rate_wsls/${MOUSE}_$(date +%Y%m%d_%H%M%S).log"
echo "Log: $LOG"
ARGS=("$MOUSE" --workers "$WORKERS" extended_wsls_two_rates)
[[ "$MODE" == --plan-only ]] && ARGS+=(--plan-only)
"$PYTHON" -u extra_tools/flat_start_pool_two_rate_wsls.py "${ARGS[@]}" 2>&1 | tee -a "$LOG"
[[ "$MODE" == --plan-only ]] && exit 0
# All windows must now resume-skip; this pass generates the original global figure set.
"$PYTHON" -u extra_tools/run_two_rate_wsls.py "$MOUSE" --sliding-only --resume \
  --optimizer lbfgs --window-parallel-workers 1 --rolling-workers 1 \
  --rolling-threads-per-worker 1 2>&1 | tee -a "$LOG"
