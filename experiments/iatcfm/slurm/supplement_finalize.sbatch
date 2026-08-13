#!/bin/bash
#SBATCH --job-name=ia_sup_final
#SBATCH --account=__SLURM_ACCOUNT__
#SBATCH --partition=8gpus
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=__RAFM_WORK__/logs/flow-slm/%x-%j.out
#SBATCH --error=__RAFM_WORK__/logs/flow-slm/%x-%j.err

set -euo pipefail
PROJECT=__RAFM_PROJECT__
PY=__RAFM_PYTHON__
OUT=$PROJECT/outputs/iatcfm/final_supplement
RUN_ID=${SLURM_JOB_ID:-manual_$(date +%Y%m%dT%H%M%S)}
cd "$PROJECT"; mkdir -p "$OUT"
for stage in core semantic robustness; do
  test "$(jq -r .status outputs/iatcfm/supplement_state/$stage/completed.json)" = completed
done
"$PY" tools/iatcfm/make_depth_tradeoff.py --project "$PROJECT" --output-dir "$OUT/figures"
test "$(jq -r .status "$OUT/secondary_statistics.json")" = completed
test "$(jq -r .status "$OUT/semantic/summary.json")" = completed
test "$(jq -r .status "$OUT/robustness.json")" = completed
test "$(jq -r .status "$OUT/blind_listening/protocol.json")" = stimuli_ready_human_judgments_pending
ARCHIVE=$PROJECT/outputs/iatcfm/iatcfm_final_supplement_${RUN_ID}.tar.gz
tar -czf "$ARCHIVE.tmp" \
  -C "$PROJECT" outputs/iatcfm/final_supplement \
  outputs/iatcfm/supplement_state \
  outputs/iatcfm/supplement_semantic/matrices \
  outputs/iatcfm/supplement_decoded_core_jobs.tsv \
  outputs/iatcfm/supplement_decoded_robustness_jobs.tsv \
  outputs/iatcfm/supplement_rollout_core_jobs.tsv \
  outputs/iatcfm/supplement_rollout_robustness_jobs.tsv
mv "$ARCHIVE.tmp" "$ARCHIVE"
sha256sum "$ARCHIVE" > "$ARCHIVE.sha256"
printf '{"status":"completed","job_id":"%s","archive":"%s","archive_sha256":"%s","human_listening":"stimuli_ready_judgments_pending"}\n' \
  "$RUN_ID" "$ARCHIVE" "$(cut -d' ' -f1 "$ARCHIVE.sha256")" > "$OUT/completed.json.tmp"
mv "$OUT/completed.json.tmp" "$OUT/completed.json"
