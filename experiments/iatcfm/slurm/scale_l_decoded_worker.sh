#!/bin/bash
set -euo pipefail

INDEX=${SLURM_ARRAY_TASK_ID:?missing SLURM_ARRAY_TASK_ID}
PROJECT=__RAFM_PROJECT__
PY=__RAFM_PYTHON__
JOBS=$PROJECT/outputs/iatcfm/scale_l_decoded_jobs.tsv
LINE=$(sed -n "$((INDEX + 2))p" "$JOBS")
IFS=$'\t' read -r TASK_ID PROTOCOL SYSTEM TRAIN_SEED SPLIT MANIFEST CHECKPOINT OFFSET LIMIT <<< "$LINE"
LIMIT=${LIMIT%$'\r'}
test "$TASK_ID" = "$INDEX"
OUT=$PROJECT/outputs/iatcfm/scale_l_decoded/$PROTOCOL/$SYSTEM/seed_$TRAIN_SEED/$SPLIT/chunk_$OFFSET
mkdir -p "$OUT"
if [[ -s "$OUT/per_sample_metrics.csv" ]] && \
   [[ "$(($(wc -l < "$OUT/per_sample_metrics.csv") - 1))" -eq "$LIMIT" ]]; then
  echo "skip completed Scale-L decoded task=$TASK_ID"; exit 0
fi
PROTOCOL_ARGS=()
if [[ "$PROTOCOL" == oracle_semantic ]]; then PROTOCOL_ARGS=(--fixed_future_semantics); fi
success=0
for attempt in 1 2 3; do
  if "$PY" tools/evaluation/eval_tcfm_decoded.py \
      --method "$SYSTEM" --training_seed "$TRAIN_SEED" --adaptation_ckpt "$CHECKPOINT" \
      --audio_root __RAFM_WORK__/cache/torchaudio/LibriSpeech \
      --manifest "$MANIFEST" --output_dir "$OUT" --offset "$OFFSET" --limit "$LIMIT" \
      --seed 1729 --ode_steps 32 --temperature 0.8 --token_temperature 0.8 --cfg_scale 0.3 \
      --whisper_cache __RAFM_WORK__/cache/whisper \
      --reference_text_cache "outputs/iatcfm/reference_transcripts/$SPLIT" \
      "${PROTOCOL_ARGS[@]}"; then success=1; break; fi
  echo "Scale-L decoded retry task=$TASK_ID attempt=$attempt/3" >&2
  if [[ "$attempt" -lt 3 ]]; then sleep 15; fi
done
[[ "$success" -eq 1 ]]
test "$(($(wc -l < "$OUT/per_sample_metrics.csv") - 1))" -eq "$LIMIT"
