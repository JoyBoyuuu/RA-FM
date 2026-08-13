#!/bin/bash
#SBATCH --job-name=zrc_final
#SBATCH --account=mst114566
#SBATCH --partition=8gpus
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=__RAFM_WORK__/logs/flow-slm/%x-%A_%a.out
#SBATCH --error=__RAFM_WORK__/logs/flow-slm/%x-%A_%a.err

set -euo pipefail
: "${FINALIZE_MATRIX:?set FINALIZE_MATRIX}"
: "${MANIFEST_DIR:?set MANIFEST_DIR}"
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 2))p" "$FINALIZE_MATRIX")
IFS=$'\t' read -r SYSTEM SEED SCORE_ROOT SUBMISSION_DIR <<< "$LINE"
WORKDIR=__RAFM_WORK__
PROJECT_DIR=$WORKDIR/flow-slm
SUBSETS=(lexical_dev lexical_test syntactic_dev syntactic_test)
source "$WORKDIR/miniforge3/etc/profile.d/conda.sh"
conda activate flow
cd "$PROJECT_DIR"
for SUBSET in "${SUBSETS[@]}"; do
  TARGET=$SCORE_ROOT/$SUBSET
  mapfile -t CHUNKS < <(find "$TARGET/chunks" -mindepth 1 -maxdepth 1 -type d -name 'chunk_*' | sort -V)
  if [[ ${#CHUNKS[@]} -eq 0 ]]; then
    echo "no chunks for $SYSTEM seed=$SEED subset=$SUBSET" >&2
    exit 1
  fi
  ARGS=()
  for CHUNK in "${CHUNKS[@]}"; do ARGS+=(--input_dir "$CHUNK"); done
  python tools/benchmarks/combine_semantic_score_chunks.py \
    --manifest "$MANIFEST_DIR/$SUBSET.csv" \
    "${ARGS[@]}" \
    --output_dir "$TARGET"
done

export SCORE_ROOT SUBMISSION_DIR MANIFEST_DIR
bash "$PROJECT_DIR/experiments/tcfm_redesign_20260727/slurm/run_zerospeech_official.sh"
[[ -s "$SUBMISSION_DIR/official_summary.json" ]]
