#!/bin/bash
set -euo pipefail
INDEX=${SLURM_ARRAY_TASK_ID:?missing SLURM_ARRAY_TASK_ID}
MATRIX=${IA_GENPPL_MATRIX:?set IA_GENPPL_MATRIX}
PY=__RAFM_PYTHON__
LINE=$(sed -n "$((INDEX + 2))p" "$MATRIX")
IFS=$'\t' read -r TASK_ID INPUT OUT <<< "$LINE"
OUT=${OUT%$'\r'}
test "$TASK_ID" = "$INDEX"
if [[ -s "$OUT/summary.json" && "$(jq -r .n "$OUT/summary.json")" -gt 0 ]]; then
  echo "skip genPPL task=$TASK_ID"; exit 0
fi
success=0
for attempt in 1 2 3; do
  if "$PY" tools/evaluation/eval_generated_text_ppl.py \
      --input_csv "$INPUT" --output_dir "$OUT" --model_name gpt2 \
      --local_files_only --bootstrap_draws 10000 --seed 20260805; then
    success=1; break
  fi
  echo "genPPL retry task=$TASK_ID attempt=$attempt/3" >&2
  [[ "$attempt" -eq 3 ]] || sleep 20
done
[[ "$success" -eq 1 ]]; test -s "$OUT/summary.json"
