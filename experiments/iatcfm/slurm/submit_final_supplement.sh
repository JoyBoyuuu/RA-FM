#!/bin/bash
set -euo pipefail
PROJECT=__RAFM_PROJECT__
cd "$PROJECT"
SMOKE_JOB=${1:?usage: $0 COMPLETED_SMOKE_JOB_ID}
test "$(sacct -j "$SMOKE_JOB" -X -n -o State | awk 'NF{print $1; exit}')" = COMPLETED
test "$(jq -r .status outputs/iatcfm/supplement_smoke/completed.json)" = completed
CORE=$(sbatch --parsable --dependency=afterok:"$SMOKE_JOB" experiments/iatcfm/slurm/supplement_core_32gpu.sbatch)
SEMANTIC=$(sbatch --parsable --dependency=afterok:"$CORE" experiments/iatcfm/slurm/supplement_semantic_32gpu.sbatch)
ROBUSTNESS=$(sbatch --parsable --dependency=afterok:"$CORE" experiments/iatcfm/slurm/supplement_robustness_32gpu.sbatch)
FINAL=$(sbatch --parsable --dependency=afterok:"$SEMANTIC:$ROBUSTNESS" experiments/iatcfm/slurm/supplement_finalize.sbatch)
mkdir -p outputs/iatcfm/supplement_state
printf '{"submitted":"%s","smoke_job":"%s","core_job":"%s","semantic_job":"%s","robustness_job":"%s","final_job":"%s"}\n' \
  "$(date -Is)" "$SMOKE_JOB" "$CORE" "$SEMANTIC" "$ROBUSTNESS" "$FINAL" \
  > outputs/iatcfm/supplement_state/submission.json.tmp
mv outputs/iatcfm/supplement_state/submission.json.tmp outputs/iatcfm/supplement_state/submission.json
cat outputs/iatcfm/supplement_state/submission.json
