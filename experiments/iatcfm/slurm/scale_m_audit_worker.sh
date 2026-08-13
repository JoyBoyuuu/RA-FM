#!/bin/bash
set -euo pipefail

INDEX=${SLURM_ARRAY_TASK_ID:?missing SLURM_ARRAY_TASK_ID}
PROJECT=__RAFM_PROJECT__
PY=__RAFM_PYTHON__
SYSTEMS=(C1_FULL_TCFM R1_IA2 R3_IA8)
SEEDS=(42 1234 2026)
SYSTEM=${SYSTEMS[$((INDEX / 6))]}
REST=$((INDEX % 6))
SEED=${SEEDS[$((REST / 2))]}
if [[ $((REST % 2)) -eq 0 ]]; then KIND=selected; else KIND=final; fi
SELECTION=$PROJECT/outputs/iatcfm/scale_m_selection/selection.json
STEP=$(jq -r --arg system "$SYSTEM" --argjson seed "$SEED" --arg kind "$KIND" \
  '.selections[] | select(.system==$system and .seed==$seed) | if $kind=="selected" then .selected_step else 20000 end' \
  "$SELECTION")
TAG=$(printf '%06d' "$STEP")
CONTROL_SYSTEM=C1_FULL_TCFM
if [[ "$SYSTEM" == C1_FULL_TCFM ]]; then CONTROL_SYSTEM=C0_FULL_CFM; fi
CONTROL=$PROJECT/outputs/iatcfm/scale_m/$CONTROL_SYSTEM/seed_$SEED/checkpoints/step_${TAG}.pt
CANDIDATE=$PROJECT/outputs/iatcfm/scale_m/$SYSTEM/seed_$SEED/checkpoints/step_${TAG}.pt
OUT=$PROJECT/outputs/iatcfm/scale_m_rollout_dev_audit/$SYSTEM/seed_$SEED/$KIND

if [[ -s "$OUT/summary.json" && "$(jq -r .status "$OUT/summary.json")" == completed ]]; then
  echo "skip completed Scale-M audit system=$SYSTEM seed=$SEED kind=$KIND"
  exit 0
fi
test -s "$CONTROL"; test -s "$CANDIDATE"; mkdir -p "$OUT"
"$PY" tools/iatcfm/evaluate_rollout.py \
  --manifest data/manifests/catcfm_dev_audit.jsonl \
  --audio-root __RAFM_WORK__/cache/torchaudio/LibriSpeech \
  --control-checkpoint "$CONTROL" --candidate-checkpoint "$CANDIDATE" \
  --system "$SYSTEM" --seed "$SEED" --batch-size 2 \
  --ode-steps 32 --temperature 0.8 --cfg-scale 0.3 --output-dir "$OUT"
test "$(jq -r .status "$OUT/summary.json")" = completed
