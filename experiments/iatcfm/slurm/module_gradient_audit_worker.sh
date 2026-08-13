#!/bin/bash
set -euo pipefail

INDEX=${SLURM_PROCID:-${SLURM_ARRAY_TASK_ID:?missing task index}}
PROJECT=__RAFM_PROJECT__
PY=__RAFM_PYTHON__
SYSTEMS=(R1_IA2 R1_IA2 R1_IA2 R3_IA8 R3_IA8 R3_IA8)
SEEDS=(42 1234 2026 42 1234 2026)
SYSTEM=${SYSTEMS[$INDEX]}
SEED=${SEEDS[$INDEX]}
RUN=$PROJECT/outputs/iatcfm/scale_l/$SYSTEM/seed_$SEED
OUT=$PROJECT/outputs/iatcfm/module_gradient_audit/$SYSTEM/seed_$SEED.json

if [[ -s "$OUT" ]] && [[ "$(jq -r .status "$OUT")" == completed ]]; then
  echo "skip completed module-gradient audit system=$SYSTEM seed=$SEED"
  exit 0
fi

mkdir -p "$(dirname "$OUT")"
"$PY" tools/iatcfm/module_gradient_audit.py \
  --training-metadata "$RUN/training_metadata.json" \
  --calibration "$RUN/rollout_gradient_calibration.json" \
  --output "$OUT"
test "$(jq -r .status "$OUT")" = completed
