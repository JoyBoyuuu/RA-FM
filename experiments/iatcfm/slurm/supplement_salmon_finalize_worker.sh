#!/bin/bash
set -euo pipefail
INDEX=${SLURM_ARRAY_TASK_ID:?missing SLURM_ARRAY_TASK_ID}
MATRIX=${IA_SALMON_FINALIZE_MATRIX:?set IA_SALMON_FINALIZE_MATRIX}
PROJECT=__RAFM_PROJECT__
PY=__RAFM_PYTHON__
LINE=$(sed -n "$((INDEX + 2))p" "$MATRIX")
IFS=$'\t' read -r SYSTEM SEED ROOT <<< "$LINE"
ROOT=${ROOT%$'\r'}
if [[ -s "$ROOT/salmon_metrics/summary.json" ]]; then
  echo "skip SALMon final system=$SYSTEM seed=$SEED"; exit 0
fi
mapfile -t CHUNKS < <(find "$ROOT/chunks" -mindepth 1 -maxdepth 1 -type d -name 'chunk_*' | sort -V)
[[ ${#CHUNKS[@]} -gt 0 ]]
ARGS=(); for CHUNK in "${CHUNKS[@]}"; do ARGS+=(--input_dir "$CHUNK"); done
"$PY" tools/benchmarks/combine_semantic_score_chunks.py \
  --manifest "$PROJECT/external_data/salmon/audio_manifest.csv" "${ARGS[@]}" --output_dir "$ROOT"
"$PY" tools/benchmarks/aggregate_salmon.py \
  --pairs "$PROJECT/external_data/salmon/pairs.csv" \
  --scores "$ROOT/per_audio_scores.csv" --output_dir "$ROOT/salmon_metrics"
test -s "$ROOT/salmon_metrics/summary.json"
