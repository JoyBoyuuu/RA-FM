#!/bin/bash
set -euo pipefail

INDEX=${SLURM_ARRAY_TASK_ID:?missing SLURM_ARRAY_TASK_ID}
PROJECT=__RAFM_PROJECT__
PY=__RAFM_PYTHON__
SYSTEMS=(R2_IA4 R1_IA2_SHARED R3_IA8_SHARED)
SEEDS=(42 1234 2026)
SYSTEM=${SYSTEMS[$((INDEX / 3))]}
SEED=${SEEDS[$((INDEX % 3))]}
OUT=$PROJECT/outputs/iatcfm/supplement_scale_l/$SYSTEM/seed_$SEED
mkdir -p "$OUT/checkpoints"

FINAL=$OUT/checkpoints/last.pt
if [[ -s "$OUT/completed.json" && -s "$FINAL" ]]; then
  "$PY" tools/testing/validate_training_checkpoint.py "$FINAL"
  test "$(jq -r .step "$OUT/completed.json")" -eq 20000
  echo "skip completed supplement training system=$SYSTEM seed=$SEED"
  exit 0
fi

COMMON=(
  --train_manifest data/manifests/iatcfm_scale_l_train.jsonl
  --valid_manifest data/manifests/catcfm_dev_select.jsonl
  --audio_root __RAFM_WORK__/cache/torchaudio/LibriSpeech
  --output_dir "$OUT" --experiment_family iatcfm_final_supplement --system_name "$SYSTEM"
  --transformer_blocks 28 --trainable_scope full_flow_slm --train_semantic_predictor
  --flowhead_lr 3e-5 --transformer_lr 3e-6 --semantic_lr 3e-6
  --input_projection_lr 3e-6 --embedding_lr 3e-6 --cfg_lr 3e-6
  --cfg_dropout_prob 0.05 --delta_kl 0 --batch_size 1 --gradient_accumulation 8
  --steps 20000 --eval_every 1000 --valid_batches 8 --warmup_steps 1000
  --rollout_calibration_batches 3 --target_rollout_grad_ratio 0.10
  --rollout_eval_steps 32 --rollout_temperature 0.8 --rollout_cfg_scale 0.3
  --gradient_checkpointing --rollout_flowhead_checkpointing
  --require_all_group_gradients --seed "$SEED"
)
case "$SYSTEM" in
  R2_IA4)
    METHOD=(--system full_tcfm --lambda_trajectory 0.1 --lambda_boundary 0.1 --rollout_steps 4 --checkpoint_steps 1000,2000,5000,10000,20000)
    ;;
  R1_IA2_SHARED)
    METHOD=(--system full_tcfm --lambda_trajectory 0.1 --lambda_boundary 0.1 --rollout_steps 2 --fixed_rollout_lambda 0.010633892245761913 --checkpoint_steps 20000)
    ;;
  R3_IA8_SHARED)
    METHOD=(--system full_tcfm --lambda_trajectory 0.1 --lambda_boundary 0.1 --rollout_steps 8 --fixed_rollout_lambda 0.009390320011627571 --checkpoint_steps 20000)
    ;;
  *) exit 2 ;;
esac

run_once() {
  local resume=()
  if [[ -s "$FINAL" ]]; then
    if "$PY" tools/testing/validate_training_checkpoint.py "$FINAL"; then
      resume=(--resume "$FINAL")
    else
      local stamp; stamp=$(date +%Y%m%dT%H%M%S)
      mv "$FINAL" "$OUT/checkpoints/last.corrupt.$stamp.pt"
    fi
  fi
  "$PY" tools/training/train_catcfm_family_a.py "${COMMON[@]}" "${METHOD[@]}" "${resume[@]}"
}

success=0
for attempt in 1 2 3; do
  if run_once; then success=1; break; fi
  echo "supplement training retry system=$SYSTEM seed=$SEED attempt=$attempt/3" >&2
  [[ "$attempt" -eq 3 ]] || sleep 20
done
[[ "$success" -eq 1 ]]
"$PY" tools/testing/validate_training_checkpoint.py "$FINAL"
test -s "$OUT/checkpoints/step_020000.pt"
test "$(jq 'length' "$OUT/history.json")" -eq 20
test "$(jq -r .ia_tcfm.enabled "$OUT/training_metadata.json")" = true
if [[ "$SYSTEM" == *_SHARED ]]; then
  test "$(jq -r .mode "$OUT/rollout_gradient_calibration.json")" = fixed_shared_coefficient
  test "$(jq -r .calibration_batches "$OUT/rollout_gradient_calibration.json")" -eq 0
fi
rm -f "$OUT/failed.json"
printf '{"status":"completed","job_id":"%s","system":"%s","seed":%s,"step":20000}\n' \
  "$SLURM_JOB_ID" "$SYSTEM" "$SEED" > "$OUT/completed.json.tmp"
mv "$OUT/completed.json.tmp" "$OUT/completed.json"
