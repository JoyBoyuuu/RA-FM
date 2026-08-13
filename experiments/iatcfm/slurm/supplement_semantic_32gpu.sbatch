#!/bin/bash
#SBATCH --job-name=ia_sup_sem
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
STATE=$PROJECT/outputs/iatcfm/supplement_state/semantic
LOG=__RAFM_WORK__/logs/flow-slm/ia_supplement_semantic
MATRIX_DIR=$PROJECT/outputs/iatcfm/supplement_semantic/matrices
export TMPDIR=__RAFM_WORK__/tmp HF_HOME=__RAFM_WORK__/cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TORCH_HOME=__RAFM_WORK__/cache/torch XDG_CACHE_HOME=__RAFM_WORK__/cache
export TRITON_CACHE_DIR=__RAFM_WORK__/cache/triton PYTHONPATH=$PROJECT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" "$STATE" "$LOG" "$MATRIX_DIR"; cd "$PROJECT"
exec 9>"$STATE/campaign.lock"; flock -n 9 || exit 75
run_stage() {
  local name=$1 worker=$2 count=$3; shift 3
  local marker=$STATE/$name.done; [[ ! -s "$marker" ]] || { echo "skip stage=$name"; return; }
  local ok=0
  for attempt in 1 2 3; do
    if env "$@" srun --kill-on-bad-exit=1 --wait=0 --nodes=4 --ntasks=32 --ntasks-per-node=8 \
      --cpus-per-task=8 --gpus-per-task=1 --gpu-bind=single:1 \
      --output="$LOG/${name}-${SLURM_JOB_ID}_%t.out" --error="$LOG/${name}-${SLURM_JOB_ID}_%t.err" \
      bash experiments/tcfm_redesign_20260727/slurm/packed_stage_worker.sh "$worker" "$count" "$STATE/$name"; then ok=1; break; fi
    echo "semantic stage=$name retry=$attempt/3" >&2; [[ "$attempt" -eq 3 ]] || sleep 20
  done
  [[ "$ok" -eq 1 ]]; printf '{"stage":"%s","status":"completed"}\n' "$name" > "$marker.tmp"; mv "$marker.tmp" "$marker"
}
test "$(jq -r .status outputs/iatcfm/supplement_state/core/completed.json)" = completed
"$PY" tools/iatcfm/prepare_supplement_semantic_jobs.py --project "$PROJECT" --output-dir "$MATRIX_DIR"
ZERO_TASKS=$(jq -r .zerospeech_score_tasks "$MATRIX_DIR/metadata.json")
SALMON_TASKS=$(jq -r .salmon_score_tasks "$MATRIX_DIR/metadata.json")
run_stage zerospeech_score experiments/iatcfm/slurm/supplement_semantic_score_worker.sh "$ZERO_TASKS" \
  IA_SEMANTIC_MATRIX="$MATRIX_DIR/zerospeech_score.tsv"
run_stage zerospeech_finalize experiments/tcfm_redesign_20260727/slurm/finalize_zerospeech_matrix.sbatch 15 \
  FINALIZE_MATRIX="$MATRIX_DIR/zerospeech_finalize.tsv" MANIFEST_DIR="$PROJECT/external_data/zerospeech/manifests"
run_stage salmon_score experiments/iatcfm/slurm/supplement_semantic_score_worker.sh "$SALMON_TASKS" \
  IA_SEMANTIC_MATRIX="$MATRIX_DIR/salmon_score.tsv"
run_stage salmon_finalize experiments/iatcfm/slurm/supplement_salmon_finalize_worker.sh 15 \
  IA_SALMON_FINALIZE_MATRIX="$MATRIX_DIR/salmon_finalize.tsv"
"$PY" tools/iatcfm/prepare_genppl_jobs.py \
  --input-root outputs/iatcfm/scale_l_decoded --input-root outputs/iatcfm/supplement_decoded/core \
  --output-root outputs/iatcfm/supplement_semantic/genppl --matrix "$MATRIX_DIR/genppl.tsv"
run_stage genppl experiments/iatcfm/slurm/supplement_genppl_worker.sh 60 \
  IA_GENPPL_MATRIX="$MATRIX_DIR/genppl.tsv"
"$PY" tools/iatcfm/summarize_semantic_supplement.py \
  --root outputs/iatcfm/supplement_semantic --output-dir outputs/iatcfm/final_supplement/semantic
printf '{"status":"completed","job_id":"%s","zerospeech_tasks":%s,"salmon_tasks":%s,"genppl_tasks":60}\n' \
  "$SLURM_JOB_ID" "$ZERO_TASKS" "$SALMON_TASKS" > "$STATE/completed.json.tmp"
mv "$STATE/completed.json.tmp" "$STATE/completed.json"
