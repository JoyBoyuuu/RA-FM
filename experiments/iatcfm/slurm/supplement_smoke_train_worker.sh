#!/bin/bash
set -euo pipefail
INDEX=${SLURM_PROCID:?missing SLURM_PROCID}
PROJECT=__RAFM_PROJECT__
PY=__RAFM_PYTHON__
SYSTEMS=(R2_IA4 R1_IA2_SHARED R3_IA8_SHARED)
SYSTEM=${SYSTEMS[$INDEX]}
OUT=$PROJECT/outputs/iatcfm/supplement_smoke/$SLURM_JOB_ID/$SYSTEM
COMMON=(
  --train_manifest data/manifests/iatcfm_scale_l_train.jsonl --valid_manifest data/manifests/catcfm_dev_select.jsonl
  --audio_root __RAFM_WORK__/cache/torchaudio/LibriSpeech --output_dir "$OUT"
  --experiment_family iatcfm_supplement_smoke --system_name "$SYSTEM"
  --transformer_blocks 28 --trainable_scope full_flow_slm --train_semantic_predictor
  --flowhead_lr 3e-5 --transformer_lr 3e-6 --semantic_lr 3e-6 --input_projection_lr 3e-6 --embedding_lr 3e-6 --cfg_lr 3e-6
  --cfg_dropout_prob 0.05 --delta_kl 0 --batch_size 1 --gradient_accumulation 1 --steps 2 --eval_every 1
  --train_limit 2 --valid_limit 2 --valid_batches 1 --warmup_steps 1 --rollout_calibration_batches 1
  --target_rollout_grad_ratio 0.10 --rollout_eval_steps 4 --rollout_temperature 0.8 --rollout_cfg_scale 0.3
  --gradient_checkpointing --rollout_flowhead_checkpointing --require_all_group_gradients --checkpoint_steps 2 --seed 42
)
case "$SYSTEM" in
  R2_IA4) METHOD=(--system full_tcfm --lambda_trajectory 0.1 --lambda_boundary 0.1 --rollout_steps 4) ;;
  R1_IA2_SHARED) METHOD=(--system full_tcfm --lambda_trajectory 0.1 --lambda_boundary 0.1 --rollout_steps 2 --fixed_rollout_lambda 0.010633892245761913) ;;
  R3_IA8_SHARED) METHOD=(--system full_tcfm --lambda_trajectory 0.1 --lambda_boundary 0.1 --rollout_steps 8 --fixed_rollout_lambda 0.009390320011627571) ;;
esac
"$PY" tools/training/train_catcfm_family_a.py "${COMMON[@]}" "${METHOD[@]}"
"$PY" tools/testing/validate_training_checkpoint.py "$OUT/checkpoints/last.pt"
test -s "$OUT/checkpoints/step_000002.pt"
