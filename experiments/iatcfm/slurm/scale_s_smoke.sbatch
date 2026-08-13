#!/bin/bash
#SBATCH --job-name=ia_s0_smoke
#SBATCH --account=__SLURM_ACCOUNT__
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --gpus-per-node=7
#SBATCH --ntasks=7
#SBATCH --ntasks-per-node=7
#SBATCH --cpus-per-task=12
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
export TRITON_CACHE_DIR=__RAFM_WORK__/cache/triton
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$PROJECT
mkdir -p "$TMPDIR" __RAFM_WORK__/logs/flow-slm
cd "$PROJECT"

srun --kill-on-bad-exit=1 --wait=0 --nodes=1 --ntasks=7 --ntasks-per-node=7 \
  --cpus-per-task=12 --gpus-per-task=1 --gpu-bind=single:1 \
  --output="__RAFM_WORK__/logs/flow-slm/ia_s0_smoke-${SLURM_JOB_ID}_%t.out" \
  --error="__RAFM_WORK__/logs/flow-slm/ia_s0_smoke-${SLURM_JOB_ID}_%t.err" \
  bash -c '
    set -euo pipefail
    systems=(C0_FULL_CFM C1_FULL_TCFM R1_IA2 R2_IA4 R3_IA8 R4_IARANDOM R5_IAONLY)
    system=${systems[$SLURM_PROCID]}
    out=outputs/iatcfm/stage0/${system}_${SLURM_JOB_ID}
    args=(
      --train_manifest data/manifests/catcfm_train_512.jsonl
      --valid_manifest data/manifests/catcfm_dev_select.jsonl
      --audio_root __RAFM_WORK__/cache/torchaudio/LibriSpeech
      --output_dir "$out" --experiment_family iatcfm_smoke --system_name "$system"
      --transformer_blocks 28 --trainable_scope full_flow_slm --train_semantic_predictor
      --flowhead_lr 3e-5 --transformer_lr 3e-6 --semantic_lr 3e-6
      --input_projection_lr 3e-6 --embedding_lr 3e-6 --cfg_lr 3e-6
      --cfg_dropout_prob 0.05 --delta_kl 0 --batch_size 1 --gradient_accumulation 1
      --steps 1 --eval_every 1 --valid_batches 1 --warmup_steps 0
      --rollout_calibration_batches 1 --target_rollout_grad_ratio 0.10
      --rollout_eval_steps 32 --rollout_temperature 0.8 --rollout_cfg_scale 0.3
      --gradient_checkpointing --rollout_flowhead_checkpointing
      --require_all_group_gradients --seed 42
    )
    case "$system" in
      C0_FULL_CFM) args+=(--system full_cfm --lambda_trajectory 0 --lambda_boundary 0) ;;
      C1_FULL_TCFM) args+=(--system full_tcfm --lambda_trajectory 0.1 --lambda_boundary 0.1) ;;
      R1_IA2) args+=(--system full_tcfm --lambda_trajectory 0.1 --lambda_boundary 0.1 --rollout_steps 2) ;;
      R2_IA4) args+=(--system full_tcfm --lambda_trajectory 0.1 --lambda_boundary 0.1 --rollout_steps 4) ;;
      R3_IA8) args+=(--system full_tcfm --lambda_trajectory 0.1 --lambda_boundary 0.1 --rollout_steps 8) ;;
      R4_IARANDOM) args+=(--system full_tcfm --lambda_trajectory 0.1 --lambda_boundary 0.1 --rollout_step_choices 2,4,8) ;;
      R5_IAONLY) args+=(--system full_cfm --lambda_trajectory 0 --lambda_boundary 0 --rollout_step_choices 2,4,8) ;;
    esac
    __RAFM_PYTHON__ tools/training/train_catcfm_family_a.py "${args[@]}"
    test -s "$out/checkpoints/last.pt"
    test -s "$out/history.json"
    if [[ "$system" == R* ]]; then test -s "$out/rollout_gradient_calibration.json"; fi
  '

# Exercise the complete matched-rollout evaluator on the one-step artifacts.
# This catches checkpoint-loading, exact 32-step Euler, Mimi quantization, and
# atomic result-writing errors before any formal allocation is requested.
__RAFM_PYTHON__ tools/iatcfm/evaluate_rollout.py \
  --manifest data/manifests/catcfm_dev_select.jsonl \
  --audio-root __RAFM_WORK__/cache/torchaudio/LibriSpeech \
  --control-checkpoint "outputs/iatcfm/stage0/C1_FULL_TCFM_${SLURM_JOB_ID}/checkpoints/last.pt" \
  --candidate-checkpoint "outputs/iatcfm/stage0/R3_IA8_${SLURM_JOB_ID}/checkpoints/last.pt" \
  --system R3_IA8 --seed 42 --limit 4 --batch-size 1 \
  --output-dir "outputs/iatcfm/stage0/evaluator_${SLURM_JOB_ID}"
test -s "outputs/iatcfm/stage0/evaluator_${SLURM_JOB_ID}/summary.json"

printf '{"status":"completed","job_id":"%s","systems":7}\n' "$SLURM_JOB_ID" \
  > outputs/iatcfm/stage0/smoke.completed.json.tmp
mv outputs/iatcfm/stage0/smoke.completed.json.tmp outputs/iatcfm/stage0/smoke.completed.json
