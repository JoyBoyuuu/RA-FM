#!/bin/bash
#SBATCH --job-name=ia_sup_smoke
#SBATCH --account=__SLURM_ACCOUNT__
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=12
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --exclude=__SLURM_EXCLUDE_NODES__
#SBATCH --output=__RAFM_WORK__/logs/flow-slm/%x-%j.out
#SBATCH --error=__RAFM_WORK__/logs/flow-slm/%x-%j.err

set -euo pipefail
PROJECT=__RAFM_PROJECT__
PY=__RAFM_PYTHON__
export TMPDIR=__RAFM_WORK__/tmp HF_HOME=__RAFM_WORK__/cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME=__RAFM_WORK__/cache/torch XDG_CACHE_HOME=__RAFM_WORK__/cache
export TRITON_CACHE_DIR=__RAFM_WORK__/cache/triton PYTHONPATH=$PROJECT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" __RAFM_WORK__/logs/flow-slm
cd "$PROJECT"
"$PY" tools/iatcfm/prepare_supplement_manifests.py --project "$PROJECT" \
  --output-dir data/manifests --audio-root __RAFM_WORK__/cache/torchaudio/LibriSpeech
srun --kill-on-bad-exit=1 --wait=0 --nodes=1 --ntasks=3 --ntasks-per-node=3 \
  --cpus-per-task=12 --gpus-per-task=1 --gpu-bind=single:1 \
  --output="__RAFM_WORK__/logs/flow-slm/ia_sup_smoke_train-${SLURM_JOB_ID}_%t.out" \
  --error="__RAFM_WORK__/logs/flow-slm/ia_sup_smoke_train-${SLURM_JOB_ID}_%t.err" \
  bash experiments/iatcfm/slurm/supplement_smoke_train_worker.sh
BASE=outputs/iatcfm/supplement_smoke/$SLURM_JOB_ID/R2_IA4/checkpoints/step_000002.pt
for SYSTEM in R1_IA2_SHARED R3_IA8_SHARED; do
  test "$(jq -r .mode outputs/iatcfm/supplement_smoke/$SLURM_JOB_ID/$SYSTEM/rollout_gradient_calibration.json)" = fixed_shared_coefficient
done
srun --kill-on-bad-exit=1 --wait=0 --nodes=1 --ntasks=4 --ntasks-per-node=4 \
  --cpus-per-task=12 --gpus-per-task=1 --gpu-bind=single:1 \
  --output="__RAFM_WORK__/logs/flow-slm/ia_sup_smoke_eval-${SLURM_JOB_ID}_%t.out" \
  --error="__RAFM_WORK__/logs/flow-slm/ia_sup_smoke_eval-${SLURM_JOB_ID}_%t.err" \
  bash -c '
    set -euo pipefail
    PY=__RAFM_PYTHON__
    BASE=outputs/iatcfm/supplement_smoke/$SLURM_JOB_ID/R2_IA4/checkpoints/step_000002.pt
    case "$SLURM_PROCID" in
      0) SOLVER=euler; STEPS=16 ;;
      1) SOLVER=midpoint; STEPS=32 ;;
      2) SOLVER=heun; STEPS=32 ;;
      3)
        "$PY" tools/evaluation/eval_tcfm_decoded.py --method R2_IA4 --training_seed 42 \
          --adaptation_ckpt "$BASE" --audio_root __RAFM_WORK__/cache/torchaudio/LibriSpeech \
          --manifest data/manifests/iatcfm_scale_l_test_clean.jsonl \
          --output_dir outputs/iatcfm/supplement_smoke/$SLURM_JOB_ID/decoded_midpoint \
          --offset 0 --limit 1 --seed 1729 --solver midpoint --ode_steps 32 \
          --temperature 0.8 --token_temperature 0.8 --cfg_scale 0.3 --fixed_future_semantics \
          --whisper_cache __RAFM_WORK__/cache/whisper \
          --reference_text_cache outputs/iatcfm/reference_transcripts/test_clean
        exit ;;
    esac
    "$PY" tools/iatcfm/evaluate_rollout.py --manifest data/manifests/catcfm_dev_audit.jsonl \
      --audio-root __RAFM_WORK__/cache/torchaudio/LibriSpeech --control-checkpoint "$BASE" \
      --candidate-checkpoint "$BASE" --system R2_IA4 --seed 42 --limit 1 --batch-size 1 \
      --solver "$SOLVER" --ode-steps "$STEPS" \
      --output-dir outputs/iatcfm/supplement_smoke/$SLURM_JOB_ID/rollout_${SOLVER}_${STEPS}
  '
"$PY" tools/benchmarks/score_semantic_audio.py \
  --manifest external_data/salmon/audio_manifest.csv --audio_root external_data/salmon/audio \
  --output_dir outputs/iatcfm/supplement_smoke/$SLURM_JOB_ID/salmon \
  --method R2_IA4 --training_seed 42 --adaptation_ckpt "$BASE" --offset 0 --limit 4
test "$(jq -r .completed outputs/iatcfm/supplement_smoke/$SLURM_JOB_ID/salmon/summary.json)" -eq 4
printf '{"status":"completed","job_id":"%s"}\n' "$SLURM_JOB_ID" > outputs/iatcfm/supplement_smoke/completed.json.tmp
mv outputs/iatcfm/supplement_smoke/completed.json.tmp outputs/iatcfm/supplement_smoke/completed.json
