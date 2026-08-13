#!/bin/bash
#SBATCH --job-name=ia_grad_audit
#SBATCH --account=__SLURM_ACCOUNT__
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=6
#SBATCH --cpus-per-task=12
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --exclude=__SLURM_EXCLUDE_NODES__
#SBATCH --output=__RAFM_WORK__/logs/flow-slm/%x-%j.out
#SBATCH --error=__RAFM_WORK__/logs/flow-slm/%x-%j.err

set -euo pipefail
PROJECT=__RAFM_PROJECT__
PY=__RAFM_PYTHON__
STATE=$PROJECT/outputs/iatcfm/module_gradient_audit_state
export TMPDIR=__RAFM_WORK__/tmp
export HF_HOME=__RAFM_WORK__/cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME=__RAFM_WORK__/cache/torch
export XDG_CACHE_HOME=__RAFM_WORK__/cache
export TRITON_CACHE_DIR=__RAFM_WORK__/cache/triton
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$PROJECT
mkdir -p "$TMPDIR" __RAFM_WORK__/logs/flow-slm "$STATE"
cd "$PROJECT"
exec 9>"$STATE/audit.lock"
if ! flock -n 9; then exit 75; fi

if [[ -s "$STATE/completed.json" ]]; then
  test "$(jq -r .status "$STATE/completed.json")" = completed
  exit 0
fi

success=0
for attempt in 1 2; do
  if srun --kill-on-bad-exit=1 --wait=0 --ntasks=6 --ntasks-per-node=6 \
    --cpus-per-task=12 --gpus-per-task=1 --gpu-bind=single:1 \
    --output="__RAFM_WORK__/logs/flow-slm/ia_grad_audit-${SLURM_JOB_ID}_%t.out" \
    --error="__RAFM_WORK__/logs/flow-slm/ia_grad_audit-${SLURM_JOB_ID}_%t.err" \
    bash experiments/iatcfm/slurm/module_gradient_audit_worker.sh; then
    success=1
    break
  fi
  echo "module-gradient audit retry=$attempt/2" >&2
done
[[ "$success" -eq 1 ]]

"$PY" tools/iatcfm/summarize_module_gradient_audit.py \
  --input-root outputs/iatcfm/module_gradient_audit \
  --output outputs/iatcfm/module_gradient_audit_summary.json
printf '{"status":"completed","job_id":"%s","audits":6}\n' "$SLURM_JOB_ID" \
  > "$STATE/completed.json.tmp"
mv "$STATE/completed.json.tmp" "$STATE/completed.json"
