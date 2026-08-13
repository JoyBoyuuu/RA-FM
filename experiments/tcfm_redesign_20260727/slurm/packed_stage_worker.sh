#!/bin/bash
set -uo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 <worker_script> <task_count> <log_dir>" >&2
  exit 2
fi
WORKER_SCRIPT=$1
TASK_COUNT=$2
LOG_DIR=$3
RANK=${SLURM_PROCID:?missing SLURM_PROCID}
WORLD=${SLURM_NTASKS:?missing SLURM_NTASKS}
mkdir -p "$LOG_DIR"
BARRIER_ID=${SLURM_JOB_ID:-manual}_${SLURM_STEP_ID:-step}
BARRIER_ID=${BARRIER_ID//./_}
BARRIER_DIR=$LOG_DIR/.barrier_$BARRIER_ID
mkdir -p "$BARRIER_DIR"
FAILED=0

for ((TASK=RANK; TASK<TASK_COUNT; TASK+=WORLD)); do
  PREFIX=$LOG_DIR/task_$TASK
  if [[ -s "$PREFIX.status" ]] && grep -q 'status=completed' "$PREFIX.status"; then
    printf 'rank=%s task=%s status=skip_completed time=%s\n' \
      "$RANK" "$TASK" "$(date -Is)"
    continue
  fi
  printf 'rank=%s task=%s start=%s\n' "$RANK" "$TASK" "$(date -Is)" > "$PREFIX.status.tmp"
  if env SLURM_ARRAY_TASK_ID="$TASK" bash "$WORKER_SCRIPT" \
      >"$PREFIX.out" 2>"$PREFIX.err"; then
    printf 'rank=%s task=%s status=completed end=%s\n' \
      "$RANK" "$TASK" "$(date -Is)" > "$PREFIX.status.tmp"
    mv "$PREFIX.status.tmp" "$PREFIX.status"
  else
    CODE=$?
    printf 'rank=%s task=%s status=failed exit=%s end=%s\n' \
      "$RANK" "$TASK" "$CODE" "$(date -Is)" > "$PREFIX.status.tmp"
    mv "$PREFIX.status.tmp" "$PREFIX.status"
    FAILED=1
  fi
done

# This cluster terminates an srun step shortly after any rank exits, even when
# that rank succeeds.  Keep faster ranks alive until every worker has finished
# its assigned tasks, then let the complete step exit together.
printf '%s\n' "$FAILED" > "$BARRIER_DIR/rank_$RANK.tmp"
mv "$BARRIER_DIR/rank_$RANK.tmp" "$BARRIER_DIR/rank_$RANK.done"
while true; do
  DONE=$(find "$BARRIER_DIR" -maxdepth 1 -name 'rank_*.done' -type f | wc -l)
  if ((DONE >= WORLD)); then break; fi
  sleep 5
done
exit "$FAILED"
