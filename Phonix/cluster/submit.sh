#!/usr/bin/env bash
# Submit Phonix jobs on Phoenix from this machine. DRY BY DEFAULT: prints the sbatch
# command; add --go to actually submit.
#   bash Phonix/cluster/submit.sh stage1 MOUSE KEY [--parts K] [--qos embers|inferno] [--time D-HH:MM:SS] [--cpus N] [--account ACCT] [--go]
#     --parts K splits the model x mouse into K jobs with disjoint interleaved windows
#     (byte-identical fits); after all parts finish run ONE local
#     `python Phonix/tools/run_model.py MOUSE KEY --finalize` (refuses unless every window is complete).
#     CPUs per job: <= 32 (largest nodes available to this account). Models 3-8 run in the
#     shared start pool (one start per CPU), so any CPU count is fully used.
#   bash Phonix/cluster/submit.sh stage2 MOUSE KEY [--array 1-125] [--qos ...] [--time ...] [--go]
# Refuses if a job with the same name (phx1_/phx2_<MOUSE>_<KEY>) is queued or running,
# so the same model+mouse never runs twice. Stage 2 also refuses unless every source
# model's windows are complete on the cluster (forced locally and pushed back first).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/phonix.env"
STAGE="$1"; MOUSE="$2"; KEY="$3"; shift 3
QOS=inferno; TIME=""; CPUS=24; ARRAY=""; GO=0; PARTS=1; ACCT="$ACCOUNT"
while (( $# )); do case "$1" in
  --qos) QOS="$2"; shift 2 ;; --time) TIME="$2"; shift 2 ;; --cpus) CPUS="$2"; shift 2 ;;
  --array) ARRAY="$2"; shift 2 ;; --parts) PARTS="$2"; shift 2 ;; --account) ACCT="$2"; shift 2 ;; --go) GO=1; shift ;; *) echo "unknown $1" >&2; exit 2 ;; esac; done
read -r MODEL_ID MSTAGE SOURCES < <(cd "$LOCAL_REPO" && python -c "
import sys; sys.path.insert(0,'Phonix/tools'); from phonix_models import MODELS
m=MODELS['$KEY']; print(m.model_id, m.stage, ','.join(m.sources) or '-')")
[[ "$STAGE" == "stage$MSTAGE" ]] || { echo "$KEY is a stage-$MSTAGE model" >&2; exit 2; }
RAW=${RAW_DIR[$MOUSE]}
NAME="phx${MSTAGE}_${MOUSE}_${KEY}"
(( CPUS <= 32 )) || { echo "--cpus must be <= 32" >&2; exit 2; }
if ssh -o BatchMode=yes "$REMOTE" "squeue -h -u \$USER -o %j | grep -qE '^${NAME}(_[0-9]+of[0-9]+)?\$'"; then
  echo "$NAME is already queued or running; not submitting." >&2; exit 3
fi
LOGDIR="$REMOTE_BASE/logs"
if [[ "$STAGE" == stage1 ]]; then
  [[ -n "$TIME" ]] || TIME=7-00:00:00
  CMD="cd $LOGDIR"
  for (( k=1; k<=PARTS; k++ )); do
    J=$NAME; WS=""; (( PARTS > 1 )) && { J="${NAME}_${k}of${PARTS}"; WS=",WSET=$k/$PARTS"; }
    CMD+=" && sbatch --job-name=$J --account=$ACCT --qos=$QOS --time=$TIME --cpus-per-task=$CPUS --mem=$(( CPUS * 4 ))G --export=ALL,MOUSE=$MOUSE,KEY=$KEY,RAW=$RAW$WS $REMOTE_BASE/repo/Phonix/cluster/stage1.sbatch"
  done
else
  N=$(cd "$LOCAL_REPO" && python Phonix/tools/run_model.py "$MOUSE" windows)
  [[ -n "$ARRAY" ]] || ARRAY="1-$N"
  [[ -n "$TIME" ]] || TIME=3-00:00:00
  missing=$(ssh -o BatchMode=yes "$REMOTE" "cd $REMOTE_BASE/results_sliding_window_phonix && for s in ${SOURCES//,/ }; do c=\$(grep -l '\"status\": \"complete\"' \$s/$MOUSE/full_session_matched_v1/window_*/window_manifest.json 2>/dev/null | wc -l); [ \$c -eq $N ] || echo \"\$s:\$c/$N\"; done")
  [[ -z "$missing" ]] || { echo "Sources not complete on the cluster for $MOUSE: $missing" >&2; exit 4; }
  CMD="cd $LOGDIR && sbatch --job-name=$NAME --account=$ACCT --qos=$QOS --time=$TIME --mem=8G --array=$ARRAY --export=ALL,MOUSE=$MOUSE,KEY=$KEY,RAW=$RAW,MODEL_ID=$MODEL_ID $REMOTE_BASE/repo/Phonix/cluster/stage2.sbatch"
fi
echo "$CMD"
if (( GO )); then
  ssh -o BatchMode=yes "$REMOTE" "$CMD"
else
  echo "(dry run: add --go to submit)"
fi
