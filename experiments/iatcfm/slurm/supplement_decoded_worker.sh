#!/bin/bash
set -euo pipefail
INDEX=${SLURM_ARRAY_TASK_ID:?missing SLURM_ARRAY_TASK_ID}
MATRIX=${IA_DECODED_MATRIX:?set IA_DECODED_MATRIX}
PROJECT=__RAFM_PROJECT__
PY=__RAFM_PYTHON__
LINE=$(sed -n "$((INDEX + 2))p" "$MATRIX")
IFS=$'\t' read -r TASK_ID SUITE PROTOCOL SYSTEM TRAIN_SEED CKPT_STEP SPLIT MANIFEST CHECKPOINT OUTPUT_ROOT OFFSET LIMIT SAMPLES INFERENCE_SEED PREFIX FUTURE SOLVER ODE_STEPS <<< "$LINE"
ODE_STEPS=${ODE_STEPS%$'\r'}
test "$TASK_ID" = "$INDEX"
OUT=$OUTPUT_ROOT/$PROTOCOL/$SYSTEM/seed_$TRAIN_SEED/step_$CKPT_STEP/$SPLIT/chunk_$OFFSET
EXPECTED=$((LIMIT * SAMPLES))
mkdir -p "$OUT"
if [[ -s "$OUT/per_sample_metrics.csv" ]] && [[ "$(($(wc -l < "$OUT/per_sample_metrics.csv") - 1))" -eq "$EXPECTED" ]]; then
  echo "skip decoded supplement task=$TASK_ID"; exit 0
fi
PROTOCOL_ARGS=()
[[ "$PROTOCOL" != oracle_semantic ]] || PROTOCOL_ARGS=(--fixed_future_semantics)
REFERENCE_ROOT=outputs/iatcfm/reference_transcripts/$SPLIT
[[ "$FUTURE" != 10.0 ]] || REFERENCE_ROOT=outputs/iatcfm/reference_transcripts_10s/$SPLIT
success=0
for attempt in 1 2 3; do
  if "$PY" tools/evaluation/eval_tcfm_decoded.py \
      --method "$SYSTEM" --training_seed "$TRAIN_SEED" --adaptation_ckpt "$CHECKPOINT" \
      --audio_root __RAFM_WORK__/cache/torchaudio/LibriSpeech \
      --manifest "$MANIFEST" --output_dir "$OUT" --offset "$OFFSET" --limit "$LIMIT" \
      --samples_per_prompt "$SAMPLES" --seed "$INFERENCE_SEED" \
      --prefix_sec "$PREFIX" --future_sec "$FUTURE" --solver "$SOLVER" --ode_steps "$ODE_STEPS" \
      --temperature 0.8 --token_temperature 0.8 --cfg_scale 0.3 \
      --whisper_cache __RAFM_WORK__/cache/whisper \
      --reference_text_cache "$REFERENCE_ROOT" "${PROTOCOL_ARGS[@]}"; then
    success=1; break
  fi
  echo "decoded supplement retry task=$TASK_ID attempt=$attempt/3" >&2
  [[ "$attempt" -eq 3 ]] || sleep 20
done
[[ "$success" -eq 1 ]]
test "$(($(wc -l < "$OUT/per_sample_metrics.csv") - 1))" -eq "$EXPECTED"
