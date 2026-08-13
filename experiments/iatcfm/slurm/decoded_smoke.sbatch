#!/bin/bash
#SBATCH --job-name=ia_dec_smoke
#SBATCH --account=__SLURM_ACCOUNT__
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --exclude=__SLURM_EXCLUDE_NODES__
#SBATCH --output=__RAFM_WORK__/logs/flow-slm/%x-%j.out
#SBATCH --error=__RAFM_WORK__/logs/flow-slm/%x-%j.err

set -euo pipefail
PROJECT=__RAFM_PROJECT__
export TMPDIR=__RAFM_WORK__/tmp
export HF_HOME=__RAFM_WORK__/cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME=__RAFM_WORK__/cache/torch
export XDG_CACHE_HOME=__RAFM_WORK__/cache
export PYTHONPATH=$PROJECT
cd "$PROJECT"
STEP=$(jq -r '.selections[] | select(.system=="R1_IA2" and .seed==42) | .selected_step' \
  outputs/iatcfm/selection/selection.json)
TAG=$(printf '%06d' "$STEP")
OUT=outputs/iatcfm/decoded_smoke/${SLURM_JOB_ID}
__RAFM_PYTHON__ tools/evaluation/eval_tcfm_decoded.py \
  --method R1_IA2_smoke --training_seed 42 \
  --adaptation_ckpt "outputs/iatcfm/scale_s/R1_IA2/seed_42/checkpoints/step_${TAG}.pt" \
  --audio_root __RAFM_WORK__/cache/torchaudio/LibriSpeech \
  --manifest data/manifests/catcfm_dev_audit.jsonl --output_dir "$OUT" \
  --offset 0 --limit 1 --seed 1729 --ode_steps 32 --temperature 0.8 \
  --token_temperature 0.8 --cfg_scale 0.3 --fixed_future_semantics \
  --whisper_cache __RAFM_WORK__/cache/whisper \
  --reference_text_cache outputs/iatcfm/reference_transcripts/dev_audit
test "$(($(wc -l < "$OUT/per_sample_metrics.csv") - 1))" -eq 1
