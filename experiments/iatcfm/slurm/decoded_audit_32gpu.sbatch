#!/bin/bash
#SBATCH --job-name=ia_dec_audit
#SBATCH --account=__SLURM_ACCOUNT__
#SBATCH --partition=__SLURM_32GPU_PARTITION__
#SBATCH --nodes=4
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --exclude=__SLURM_EXCLUDE_NODES__
#SBATCH --output=__RAFM_WORK__/logs/flow-slm/%x-%j.out
#SBATCH --error=__RAFM_WORK__/logs/flow-slm/%x-%j.err

set -euo pipefail
PROJECT=__RAFM_PROJECT__
PY=__RAFM_PYTHON__
STATE=$PROJECT/outputs/iatcfm/decoded_campaign_state
export TMPDIR=__RAFM_WORK__/tmp
export HF_HOME=__RAFM_WORK__/cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME=__RAFM_WORK__/cache/torch
export XDG_CACHE_HOME=__RAFM_WORK__/cache
export TRITON_CACHE_DIR=__RAFM_WORK__/cache/triton
export PYTHONPATH=$PROJECT
mkdir -p "$TMPDIR" __RAFM_WORK__/logs/flow-slm "$STATE"
cd "$PROJECT"

exec 9>"$STATE/campaign.lock"
if ! flock -n 9; then exit 75; fi
test "$(jq -r .status outputs/iatcfm/audit_summary.json)" = completed
"$PY" tools/iatcfm/prepare_decoded_jobs.py \
  --audit-summary outputs/iatcfm/audit_summary.json \
  --selection outputs/iatcfm/selection/selection.json \
  --project "$PROJECT" --output outputs/iatcfm/decoded_jobs.tsv --chunk-size 16
TASKS=$(($(wc -l < outputs/iatcfm/decoded_jobs.tsv) - 1))

if [[ "$TASKS" -gt 0 ]]; then
  success=0
  mkdir -p "$STATE/tasks"
  for attempt in 1 2 3; do
    if srun --kill-on-bad-exit=1 --wait=0 --nodes=4 --ntasks=32 --ntasks-per-node=8 \
      --cpus-per-task=8 --gpus-per-task=1 --gpu-bind=single:1 \
      --output="__RAFM_WORK__/logs/flow-slm/ia_decoded-${SLURM_JOB_ID}_%t.out" \
      --error="__RAFM_WORK__/logs/flow-slm/ia_decoded-${SLURM_JOB_ID}_%t.err" \
      bash experiments/tcfm_redesign_20260727/slurm/packed_stage_worker.sh \
        experiments/iatcfm/slurm/decoded_audit_worker.sh "$TASKS" "$STATE/tasks"; then
      success=1
      break
    fi
    echo "decoded stage retry=$attempt/3" >&2
    if [[ "$attempt" -lt 3 ]]; then sleep 20; fi
  done
  [[ "$success" -eq 1 ]]
fi

"$PY" tools/iatcfm/summarize_decoded.py \
  --input-root outputs/iatcfm/decoded_dev_audit \
  --jobs-metadata outputs/iatcfm/decoded_jobs.json \
  --output outputs/iatcfm/decoded_summary.json
printf '{"status":"completed","job_id":"%s","tasks":%s}\n' \
  "$SLURM_JOB_ID" "$TASKS" > "$STATE/completed.json.tmp"
mv "$STATE/completed.json.tmp" "$STATE/completed.json"
