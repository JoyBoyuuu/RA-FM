#!/bin/bash
set -euo pipefail
INDEX=${SLURM_ARRAY_TASK_ID:?missing SLURM_ARRAY_TASK_ID}
MATRIX=${IA_SEMANTIC_MATRIX:?set IA_SEMANTIC_MATRIX}
PROJECT=__RAFM_PROJECT__
PY=__RAFM_PYTHON__
LINE=$(sed -n "$((INDEX + 2))p" "$MATRIX")
IFS=$'\t' read -r TASK_ID BENCHMARK SYSTEM SEED CHECKPOINT MANIFEST AUDIO_ROOT OUT OFFSET LIMIT <<< "$LINE"
LIMIT=${LIMIT%$'\r'}
test "$TASK_ID" = "$INDEX"
if [[ -s "$OUT/summary.json" ]] && [[ "$(jq -r .completed "$OUT/summary.json")" -eq "$LIMIT" ]] && [[ "$(jq -r .failed "$OUT/summary.json")" -eq 0 ]]; then
  echo "skip semantic task=$TASK_ID"; exit 0
fi
mkdir -p "$OUT"
success=0
for attempt in 1 2 3; do
  if "$PY" tools/benchmarks/score_semantic_audio.py \
      --manifest "$MANIFEST" --audio_root "$AUDIO_ROOT" --output_dir "$OUT" \
      --method "$SYSTEM" --training_seed "$SEED" --adaptation_ckpt "$CHECKPOINT" \
      --batch_size 4 --offset "$OFFSET" --limit "$LIMIT"; then
    success=1; break
  fi
  echo "semantic retry benchmark=$BENCHMARK task=$TASK_ID attempt=$attempt/3" >&2
  [[ "$attempt" -eq 3 ]] || sleep 20
done
[[ "$success" -eq 1 ]]
test "$(jq -r .completed "$OUT/summary.json")" -eq "$LIMIT"
test "$(jq -r .failed "$OUT/summary.json")" -eq 0
