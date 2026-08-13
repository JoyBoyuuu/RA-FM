#!/bin/bash
#SBATCH --job-name=ia_sup_core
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
STATE=$PROJECT/outputs/iatcfm/supplement_state/core
LOG=__RAFM_WORK__/logs/flow-slm/ia_supplement_core
export TMPDIR=__RAFM_WORK__/tmp HF_HOME=__RAFM_WORK__/cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME=__RAFM_WORK__/cache/torch XDG_CACHE_HOME=__RAFM_WORK__/cache
export TRITON_CACHE_DIR=__RAFM_WORK__/cache/triton PYTHONPATH=$PROJECT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" "$STATE" "$LOG"; cd "$PROJECT"
exec 9>"$STATE/campaign.lock"; flock -n 9 || exit 75

run_stage() {
  local name=$1 worker=$2 count=$3; shift 3
  local marker=$STATE/$name.done
  [[ ! -s "$marker" ]] || { echo "skip stage=$name"; return; }
  local ok=0
  for attempt in 1 2 3; do
    if env "$@" srun --kill-on-bad-exit=1 --wait=0 --nodes=4 --ntasks=32 --ntasks-per-node=8 \
      --cpus-per-task=8 --gpus-per-task=1 --gpu-bind=single:1 \
      --output="$LOG/${name}-${SLURM_JOB_ID}_%t.out" --error="$LOG/${name}-${SLURM_JOB_ID}_%t.err" \
      bash experiments/tcfm_redesign_20260727/slurm/packed_stage_worker.sh "$worker" "$count" "$STATE/$name"; then ok=1; break; fi
    echo "core stage=$name retry=$attempt/3" >&2; [[ "$attempt" -eq 3 ]] || sleep 20
  done
  [[ "$ok" -eq 1 ]]
  printf '{"stage":"%s","status":"completed","time":"%s"}\n' "$name" "$(date -Is)" > "$marker.tmp"; mv "$marker.tmp" "$marker"
}

test "$(jq -r .status outputs/iatcfm/scale_l_campaign_state/completed.json)" = completed
test "$(jq -r .status outputs/iatcfm/supplement_smoke/completed.json)" = completed
"$PY" tools/iatcfm/prepare_supplement_manifests.py --project "$PROJECT" \
  --output-dir data/manifests --audio-root __RAFM_WORK__/cache/torchaudio/LibriSpeech
run_stage train experiments/iatcfm/slurm/supplement_train_worker.sh 9
for system in R2_IA4 R1_IA2_SHARED R3_IA8_SHARED; do
  for seed in 42 1234 2026; do test "$(jq -r .status outputs/iatcfm/supplement_scale_l/$system/seed_$seed/completed.json)" = completed; done
done
"$PY" tools/iatcfm/prepare_supplement_rollout_jobs.py --project "$PROJECT" --suite core \
  --output outputs/iatcfm/supplement_rollout_core_jobs.tsv
ROLLOUT_TASKS=$(jq -r .tasks outputs/iatcfm/supplement_rollout_core_jobs.json)
run_stage rollout experiments/iatcfm/slurm/supplement_rollout_worker.sh "$ROLLOUT_TASKS" \
  IA_ROLLOUT_MATRIX="$PROJECT/outputs/iatcfm/supplement_rollout_core_jobs.tsv"
"$PY" tools/iatcfm/prepare_supplement_decoded_jobs.py --project "$PROJECT" --suite core \
  --output outputs/iatcfm/supplement_decoded_core_jobs.tsv --chunk-size 16
DECODED_TASKS=$(jq -r .tasks outputs/iatcfm/supplement_decoded_core_jobs.json)
run_stage decoded experiments/iatcfm/slurm/supplement_decoded_worker.sh "$DECODED_TASKS" \
  IA_DECODED_MATRIX="$PROJECT/outputs/iatcfm/supplement_decoded_core_jobs.tsv"
"$PY" tools/iatcfm/summarize_final_supplement.py \
  --input-root outputs/iatcfm/scale_l_decoded --input-root outputs/iatcfm/supplement_decoded/core \
  --project "$PROJECT" --output outputs/iatcfm/final_supplement/secondary_statistics.json --bootstrap-draws 10000
"$PY" tools/iatcfm/prepare_blind_listening.py \
  --input-root outputs/iatcfm/scale_l_decoded --input-root outputs/iatcfm/supplement_decoded/core \
  --output-dir outputs/iatcfm/final_supplement/blind_listening --trials-per-pair 30
printf '{"status":"completed","job_id":"%s","training_runs":9,"rollout_tasks":%s,"decoded_tasks":%s}\n' \
  "$SLURM_JOB_ID" "$ROLLOUT_TASKS" "$DECODED_TASKS" > "$STATE/completed.json.tmp"
mv "$STATE/completed.json.tmp" "$STATE/completed.json"
