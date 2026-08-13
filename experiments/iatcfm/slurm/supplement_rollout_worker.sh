#!/bin/bash
set -euo pipefail
INDEX=${SLURM_ARRAY_TASK_ID:?missing SLURM_ARRAY_TASK_ID}
MATRIX=${IA_ROLLOUT_MATRIX:?set IA_ROLLOUT_MATRIX}
PROJECT=__RAFM_PROJECT__
PY=__RAFM_PYTHON__
LINE=$(sed -n "$((INDEX + 2))p" "$MATRIX")
IFS=$'\t' read -r TASK_ID SUITE SYSTEM SEED CKPT_STEP MANIFEST CONTROL CANDIDATE OUT LIMIT SOLVER ODE_STEPS PREFIX FUTURE <<< "$LINE"
FUTURE=${FUTURE%$'\r'}
test "$TASK_ID" = "$INDEX"
if [[ -s "$OUT/summary.json" && "$(jq -r .status "$OUT/summary.json")" = completed ]]; then
  echo "skip rollout supplement task=$TASK_ID"; exit 0
fi
test -s "$CONTROL"; test -s "$CANDIDATE"; mkdir -p "$OUT"
success=0
for attempt in 1 2 3; do
  if "$PY" tools/iatcfm/evaluate_rollout.py \
      --manifest "$MANIFEST" --audio-root __RAFM_WORK__/cache/torchaudio/LibriSpeech \
      --control-checkpoint "$CONTROL" --candidate-checkpoint "$CANDIDATE" \
      --system "$SYSTEM" --seed "$SEED" --batch-size 2 --limit "$LIMIT" \
      --solver "$SOLVER" --ode-steps "$ODE_STEPS" --prefix-sec "$PREFIX" --future-sec "$FUTURE" \
      --temperature 0.8 --cfg-scale 0.3 --output-dir "$OUT"; then
    success=1; break
  fi
  echo "rollout supplement retry task=$TASK_ID attempt=$attempt/3" >&2
  [[ "$attempt" -eq 3 ]] || sleep 20
done
[[ "$success" -eq 1 ]]
test "$(jq -r .status "$OUT/summary.json")" = completed
