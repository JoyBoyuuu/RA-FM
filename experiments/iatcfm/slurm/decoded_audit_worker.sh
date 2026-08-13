#!/bin/bash
set -euo pipefail

INDEX=${SLURM_ARRAY_TASK_ID:?missing SLURM_ARRAY_TASK_ID}
PROJECT=__RAFM_PROJECT__
PY=__RAFM_PYTHON__
JOBS=${IATCFM_DECODED_JOBS:-$PROJECT/outputs/iatcfm/decoded_jobs.tsv}
DECODED_ROOT=${IATCFM_DECODED_ROOT:-$PROJECT/outputs/iatcfm/decoded_dev_audit}
REFERENCE_ROOT=${IATCFM_REFERENCE_ROOT:-$PROJECT/outputs/iatcfm/reference_transcripts/dev_audit}
LINE=$(sed -n "$((INDEX + 2))p" "$JOBS")
IFS=$'\t' read -r TASK_ID COMPARISON ROLE TRAIN_SEED STEP CHECKPOINT OFFSET LIMIT <<< "$LINE"
# Be robust to manifests produced by older csv defaults.
LIMIT=${LIMIT%$'\r'}
test "$TASK_ID" = "$INDEX"
OUT=$DECODED_ROOT/$COMPARISON/$ROLE/seed_$TRAIN_SEED/chunk_$OFFSET
mkdir -p "$OUT"

if [[ -s "$OUT/per_sample_metrics.csv" ]]; then
  rows=$(($(wc -l < "$OUT/per_sample_metrics.csv") - 1))
  if [[ "$rows" -eq "$LIMIT" ]]; then
    echo "skip completed decoded task=$TASK_ID comparison=$COMPARISON role=$ROLE"
    exit 0
  fi
fi

success=0
for attempt in 1 2 3; do
  if "$PY" tools/evaluation/eval_tcfm_decoded.py \
      --method "${COMPARISON}__${ROLE}" --training_seed "$TRAIN_SEED" \
      --adaptation_ckpt "$CHECKPOINT" \
      --audio_root __RAFM_WORK__/cache/torchaudio/LibriSpeech \
      --manifest data/manifests/catcfm_dev_audit.jsonl \
      --output_dir "$OUT" --offset "$OFFSET" --limit "$LIMIT" \
      --seed 1729 --ode_steps 32 --temperature 0.8 --token_temperature 0.8 \
      --cfg_scale 0.3 --fixed_future_semantics \
      --whisper_cache __RAFM_WORK__/cache/whisper \
      --reference_text_cache "$REFERENCE_ROOT"; then
    success=1
    break
  fi
  echo "decoded retry task=$TASK_ID attempt=$attempt/3" >&2
  if [[ "$attempt" -lt 3 ]]; then sleep 15; fi
done
[[ "$success" -eq 1 ]]
test -s "$OUT/per_sample_metrics.csv"
test "$(($(wc -l < "$OUT/per_sample_metrics.csv") - 1))" -eq "$LIMIT"
