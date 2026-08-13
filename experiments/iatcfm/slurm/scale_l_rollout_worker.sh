#!/bin/bash
set -euo pipefail

INDEX=${SLURM_ARRAY_TASK_ID:?missing SLURM_ARRAY_TASK_ID}
PROJECT=__RAFM_PROJECT__
PY=__RAFM_PYTHON__
SYSTEMS=(C1_FULL_TCFM R1_IA2 R3_IA8)
SEEDS=(42 1234 2026)
SPLITS=(test_clean test_other)
SYSTEM=${SYSTEMS[$((INDEX / 6))]}
REST=$((INDEX % 6))
SEED=${SEEDS[$((REST / 2))]}
SPLIT=${SPLITS[$((REST % 2))]}
CONTROL_SYSTEM=C1_FULL_TCFM
if [[ "$SYSTEM" == C1_FULL_TCFM ]]; then CONTROL_SYSTEM=C0_FULL_CFM; fi
CONTROL=$PROJECT/outputs/iatcfm/scale_l/$CONTROL_SYSTEM/seed_$SEED/checkpoints/step_020000.pt
CANDIDATE=$PROJECT/outputs/iatcfm/scale_l/$SYSTEM/seed_$SEED/checkpoints/step_020000.pt
OUT=$PROJECT/outputs/iatcfm/scale_l_rollout/$SPLIT/$SYSTEM/seed_$SEED
MANIFEST=$PROJECT/data/manifests/iatcfm_scale_l_${SPLIT}.jsonl
if [[ -s "$OUT/summary.json" && "$(jq -r .status "$OUT/summary.json")" == completed ]]; then
  echo "skip completed Scale-L rollout $SPLIT $SYSTEM seed=$SEED"; exit 0
fi
test -s "$CONTROL"; test -s "$CANDIDATE"; mkdir -p "$OUT"
"$PY" tools/iatcfm/evaluate_rollout.py \
  --manifest "$MANIFEST" --audio-root __RAFM_WORK__/cache/torchaudio/LibriSpeech \
  --control-checkpoint "$CONTROL" --candidate-checkpoint "$CANDIDATE" \
  --system "$SYSTEM" --seed "$SEED" --batch-size 2 \
  --ode-steps 32 --temperature 0.8 --cfg-scale 0.3 --output-dir "$OUT"
test "$(jq -r .status "$OUT/summary.json")" = completed
