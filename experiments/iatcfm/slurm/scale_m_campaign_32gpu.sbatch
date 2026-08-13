#!/bin/bash
#SBATCH --job-name=ia_m20k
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
STATE=$PROJECT/outputs/iatcfm/scale_m_campaign_state
export TMPDIR=__RAFM_WORK__/tmp
export HF_HOME=__RAFM_WORK__/cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME=__RAFM_WORK__/cache/torch
export XDG_CACHE_HOME=__RAFM_WORK__/cache
export TRITON_CACHE_DIR=__RAFM_WORK__/cache/triton
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$PROJECT
export IATCFM_DECODED_JOBS=$PROJECT/outputs/iatcfm/scale_m_decoded_jobs.tsv
export IATCFM_DECODED_ROOT=$PROJECT/outputs/iatcfm/scale_m_decoded_dev_audit
export IATCFM_REFERENCE_ROOT=$PROJECT/outputs/iatcfm/reference_transcripts/dev_audit
mkdir -p "$TMPDIR" __RAFM_WORK__/logs/flow-slm "$STATE"
cd "$PROJECT"

exec 9>"$STATE/campaign.lock"
if ! flock -n 9; then exit 75; fi

run_stage() {
  local name=$1 worker=$2 count=$3 success=0
  mkdir -p "$STATE/$name"
  for attempt in 1 2 3; do
    if srun --kill-on-bad-exit=1 --wait=0 --nodes=4 --ntasks=32 --ntasks-per-node=8 \
      --cpus-per-task=8 --gpus-per-task=1 --gpu-bind=single:1 \
      --output="__RAFM_WORK__/logs/flow-slm/ia_m_${name}-${SLURM_JOB_ID}_%t.out" \
      --error="__RAFM_WORK__/logs/flow-slm/ia_m_${name}-${SLURM_JOB_ID}_%t.err" \
      bash experiments/tcfm_redesign_20260727/slurm/packed_stage_worker.sh \
        "$worker" "$count" "$STATE/$name"; then
      success=1; break
    fi
    echo "Scale-M stage=$name retry=$attempt/3" >&2
    if [[ "$attempt" -lt 3 ]]; then sleep 20; fi
  done
  [[ "$success" -eq 1 ]]
}

test "$(jq -r .status data/manifests/iatcfm_scale_m_metadata.json)" = frozen
test "$(wc -l < data/manifests/iatcfm_scale_m_train_4096.jsonl)" -eq 4096
run_stage train experiments/iatcfm/slurm/scale_m_train_worker.sh 12
for system in C0_FULL_CFM C1_FULL_TCFM R1_IA2 R3_IA8; do
  for seed in 42 1234 2026; do
    test "$(jq -r .status "outputs/iatcfm/scale_m/$system/seed_$seed/completed.json")" = completed
  done
done

run_stage select experiments/iatcfm/slurm/scale_m_select_worker.sh 45
"$PY" tools/iatcfm/select_checkpoints.py \
  --input-root outputs/iatcfm/scale_m_rollout_dev_select \
  --output-dir outputs/iatcfm/scale_m_selection --expected-systems 3 \
  --milestones 1000,2000,5000,10000,20000
"$PY" tools/iatcfm/summarize_scale_m_training.py \
  --training-root outputs/iatcfm/scale_m \
  --selection outputs/iatcfm/scale_m_selection/selection.json \
  --output outputs/iatcfm/scale_m_training_guardrails.json

run_stage audit experiments/iatcfm/slurm/scale_m_audit_worker.sh 18
"$PY" tools/iatcfm/summarize_audit.py \
  --input-root outputs/iatcfm/scale_m_rollout_dev_audit \
  --output outputs/iatcfm/scale_m_audit_summary.json \
  --expected-systems 3 --require-quantized-primary

"$PY" tools/iatcfm/prepare_decoded_jobs.py \
  --audit-summary outputs/iatcfm/scale_m_audit_summary.json \
  --selection outputs/iatcfm/scale_m_selection/selection.json \
  --project "$PROJECT" --training-root outputs/iatcfm/scale_m \
  --output outputs/iatcfm/scale_m_decoded_jobs.tsv --chunk-size 16
TASKS=$(($(wc -l < outputs/iatcfm/scale_m_decoded_jobs.tsv) - 1))
if [[ "$TASKS" -gt 0 ]]; then
  run_stage decoded experiments/iatcfm/slurm/decoded_audit_worker.sh "$TASKS"
fi
"$PY" tools/iatcfm/summarize_scale_m_decoded.py \
  --input-root outputs/iatcfm/scale_m_decoded_dev_audit \
  --jobs-metadata outputs/iatcfm/scale_m_decoded_jobs.json \
  --scale-s-root outputs/iatcfm/decoded_dev_audit \
  --training-guardrails outputs/iatcfm/scale_m_training_guardrails.json \
  --output outputs/iatcfm/scale_m_decoded_summary.json --bootstrap-draws 5000

printf '{"status":"completed","job_id":"%s","training_runs":12,"select_evaluations":45,"audit_evaluations":18,"decoded_tasks":%s}\n' \
  "$SLURM_JOB_ID" "$TASKS" > "$STATE/completed.json.tmp"
mv "$STATE/completed.json.tmp" "$STATE/completed.json"
