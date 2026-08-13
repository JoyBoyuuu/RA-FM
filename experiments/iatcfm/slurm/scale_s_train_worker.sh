#!/bin/bash
set -euo pipefail

INDEX=${SLURM_ARRAY_TASK_ID:?missing SLURM_ARRAY_TASK_ID}
PROJECT=__RAFM_PROJECT__
PY=__RAFM_PYTHON__
SYSTEMS=(C0_FULL_CFM C1_FULL_TCFM R1_IA2 R2_IA4 R3_IA8 R4_IARANDOM R5_IAONLY)
SEEDS=(42 1234 2026)
SYSTEM=${SYSTEMS[$((INDEX / 3))]}
SEED=${SEEDS[$((INDEX % 3))]}
OUT=$PROJECT/outputs/iatcfm/scale_s/$SYSTEM/seed_$SEED
mkdir -p "$OUT/checkpoints"

if [[ -s "$OUT/completed.json" && -s "$OUT/checkpoints/step_002000.pt" ]]; then
  echo "skip completed system=$SYSTEM seed=$SEED"
  exit 0
fi

COMMON=(
  --train_manifest data/manifests/catcfm_train_512.jsonl
  --valid_manifest data/manifests/catcfm_dev_select.jsonl
  --audio_root __RAFM_WORK__/cache/torchaudio/LibriSpeech
  --output_dir "$OUT" --experiment_family iatcfm_scale_s --system_name "$SYSTEM"
  --transformer_blocks 28 --trainable_scope full_flow_slm --train_semantic_predictor
  --flowhead_lr 3e-5 --transformer_lr 3e-6 --semantic_lr 3e-6
  --input_projection_lr 3e-6 --embedding_lr 3e-6 --cfg_lr 3e-6
  --cfg_dropout_prob 0.05 --delta_kl 0 --batch_size 1 --gradient_accumulation 8
  --steps 2000 --eval_every 200 --valid_batches 8 --warmup_steps 200
  --rollout_calibration_batches 3 --target_rollout_grad_ratio 0.10
  --rollout_eval_steps 32 --rollout_temperature 0.8 --rollout_cfg_scale 0.3
  --gradient_checkpointing --rollout_flowhead_checkpointing
  --keep-step-checkpoints --require_all_group_gradients --seed "$SEED"
)

case "$SYSTEM" in
  C0_FULL_CFM) METHOD=(--system full_cfm --lambda_trajectory 0 --lambda_boundary 0) ;;
  C1_FULL_TCFM) METHOD=(--system full_tcfm --lambda_trajectory 0.1 --lambda_boundary 0.1) ;;
  R1_IA2) METHOD=(--system full_tcfm --lambda_trajectory 0.1 --lambda_boundary 0.1 --rollout_steps 2) ;;
  R2_IA4) METHOD=(--system full_tcfm --lambda_trajectory 0.1 --lambda_boundary 0.1 --rollout_steps 4) ;;
  R3_IA8) METHOD=(--system full_tcfm --lambda_trajectory 0.1 --lambda_boundary 0.1 --rollout_steps 8) ;;
  R4_IARANDOM) METHOD=(--system full_tcfm --lambda_trajectory 0.1 --lambda_boundary 0.1 --rollout_step_choices 2,4,8) ;;
  R5_IAONLY) METHOD=(--system full_cfm --lambda_trajectory 0 --lambda_boundary 0 --rollout_step_choices 2,4,8) ;;
  *) echo "unknown system $SYSTEM" >&2; exit 2 ;;
esac

run_once() {
  local resume=()
  if [[ -s "$OUT/checkpoints/last.pt" ]]; then
    if "$PY" tools/testing/validate_training_checkpoint.py "$OUT/checkpoints/last.pt"; then
      resume=(--resume "$OUT/checkpoints/last.pt")
    else
      local stamp
      stamp=$(date +%Y%m%dT%H%M%S)
      mv "$OUT/checkpoints/last.pt" "$OUT/checkpoints/last.corrupt.$stamp.pt"
    fi
  fi
  "$PY" tools/training/train_catcfm_family_a.py \
    "${COMMON[@]}" "${METHOD[@]}" "${resume[@]}"
}

success=0
for attempt in 1 2 3; do
  if run_once; then
    success=1
    break
  fi
  echo "training retry system=$SYSTEM seed=$SEED attempt=$attempt/3" >&2
  if [[ "$attempt" -lt 3 ]]; then sleep 15; fi
done
if [[ "$success" -ne 1 ]]; then
  printf '{"status":"failed","job_id":"%s","system":"%s","seed":%s}\n' \
    "$SLURM_JOB_ID" "$SYSTEM" "$SEED" > "$OUT/failed.json.tmp"
  mv "$OUT/failed.json.tmp" "$OUT/failed.json"
  exit 1
fi

"$PY" tools/testing/validate_training_checkpoint.py "$OUT/checkpoints/last.pt"
test -s "$OUT/checkpoints/step_002000.pt"
test -s "$OUT/history.json"
test "$(jq 'length' "$OUT/history.json")" -eq 10
if [[ "$SYSTEM" == R* ]]; then test -s "$OUT/rollout_gradient_calibration.json"; fi
rm -f "$OUT/failed.json"
printf '{"status":"completed","job_id":"%s","system":"%s","seed":%s,"steps":2000}\n' \
  "$SLURM_JOB_ID" "$SYSTEM" "$SEED" > "$OUT/completed.json.tmp"
mv "$OUT/completed.json.tmp" "$OUT/completed.json"
