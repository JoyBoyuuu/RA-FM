#!/bin/bash
set -euo pipefail

INDEX=${SLURM_ARRAY_TASK_ID:?missing SLURM_ARRAY_TASK_ID}
PROJECT=__RAFM_PROJECT__
PY=__RAFM_PYTHON__
SYSTEMS=(C1_FULL_TCFM R1_IA2 R3_IA8)
SEEDS=(42 1234 2026)
STEPS=(1000 2000 5000 10000 20000)
SYSTEM=${SYSTEMS[$((INDEX / 15))]}
REST=$((INDEX % 15))
SEED=${SEEDS[$((REST / 5))]}
STEP=${STEPS[$((REST % 5))]}
TAG=$(printf '%06d' "$STEP")
CONTROL_SYSTEM=C1_FULL_TCFM
if [[ "$SYSTEM" == C1_FULL_TCFM ]]; then CONTROL_SYSTEM=C0_FULL_CFM; fi
CONTROL=$PROJECT/outputs/iatcfm/scale_m/$CONTROL_SYSTEM/seed_$SEED/checkpoints/step_${TAG}.pt
CANDIDATE=$PROJECT/outputs/iatcfm/scale_m/$SYSTEM/seed_$SEED/checkpoints/step_${TAG}.pt
OUT=$PROJECT/outputs/iatcfm/scale_m_rollout_dev_select/$SYSTEM/seed_$SEED/step_$TAG

if [[ -s "$OUT/summary.json" && "$(jq -r .status "$OUT/summary.json")" == completed ]]; then
  echo "skip completed Scale-M select system=$SYSTEM seed=$SEED step=$STEP"
  exit 0
fi
test -s "$CONTROL"; test -s "$CANDIDATE"; mkdir -p "$OUT"
"$PY" tools/iatcfm/evaluate_rollout.py \
  --manifest data/manifests/catcfm_dev_select.jsonl \
  --audio-root __RAFM_WORK__/cache/torchaudio/LibriSpeech \
  --control-checkpoint "$CONTROL" --candidate-checkpoint "$CANDIDATE" \
  --system "$SYSTEM" --seed "$SEED" --batch-size 2 \
  --ode-steps 32 --temperature 0.8 --cfg-scale 0.3 --output-dir "$OUT"
test "$(jq -r .status "$OUT/summary.json")" = completed
