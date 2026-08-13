#!/bin/bash
#SBATCH --job-name=ia_l_smoke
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
export TMPDIR=__RAFM_WORK__/tmp
export HF_HOME=__RAFM_WORK__/cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME=__RAFM_WORK__/cache/torch
export XDG_CACHE_HOME=__RAFM_WORK__/cache
export PYTHONPATH=$PROJECT
cd "$PROJECT"
srun --kill-on-bad-exit=1 --wait=0 --nodes=1 --ntasks=4 --ntasks-per-node=4 \
  --cpus-per-task=12 --gpus-per-task=1 --gpu-bind=single:1 \
  --output="__RAFM_WORK__/logs/flow-slm/ia_l_smoke-${SLURM_JOB_ID}_%t.out" \
  --error="__RAFM_WORK__/logs/flow-slm/ia_l_smoke-${SLURM_JOB_ID}_%t.err" \
  bash -c '
    set -euo pipefail
    PY=__RAFM_PYTHON__
    control=outputs/iatcfm/scale_m/C1_FULL_TCFM/seed_42/checkpoints/step_020000.pt
    candidate=outputs/iatcfm/scale_m/R1_IA2/seed_42/checkpoints/step_020000.pt
    case "$SLURM_PROCID" in
      0)
        "$PY" tools/iatcfm/evaluate_rollout.py \
          --manifest data/manifests/iatcfm_scale_l_test_clean.jsonl \
          --audio-root __RAFM_WORK__/cache/torchaudio/LibriSpeech \
          --control-checkpoint "$control" --candidate-checkpoint "$candidate" \
          --system R1_IA2 --seed 42 --limit 4 --batch-size 1 \
          --output-dir "outputs/iatcfm/scale_l_smoke/${SLURM_JOB_ID}/rollout_clean"
        ;;
      1)
        "$PY" tools/iatcfm/evaluate_rollout.py \
          --manifest data/manifests/iatcfm_scale_l_test_other.jsonl \
          --audio-root __RAFM_WORK__/cache/torchaudio/LibriSpeech \
          --control-checkpoint "$control" --candidate-checkpoint "$candidate" \
          --system R1_IA2 --seed 42 --limit 4 --batch-size 1 \
          --output-dir "outputs/iatcfm/scale_l_smoke/${SLURM_JOB_ID}/rollout_other"
        ;;
      2)
        "$PY" tools/evaluation/eval_tcfm_decoded.py --method R1_IA2 --training_seed 42 \
          --adaptation_ckpt "$candidate" --audio_root __RAFM_WORK__/cache/torchaudio/LibriSpeech \
          --manifest data/manifests/iatcfm_scale_l_test_clean.jsonl \
          --output_dir "outputs/iatcfm/scale_l_smoke/${SLURM_JOB_ID}/decoded_oracle" \
          --offset 0 --limit 1 --seed 1729 --ode_steps 32 --temperature 0.8 \
          --token_temperature 0.8 --cfg_scale 0.3 --fixed_future_semantics \
          --whisper_cache __RAFM_WORK__/cache/whisper \
          --reference_text_cache outputs/iatcfm/reference_transcripts/test_clean
        ;;
      3)
        "$PY" tools/evaluation/eval_tcfm_decoded.py --method R1_IA2 --training_seed 42 \
          --adaptation_ckpt "$candidate" --audio_root __RAFM_WORK__/cache/torchaudio/LibriSpeech \
          --manifest data/manifests/iatcfm_scale_l_test_other.jsonl \
          --output_dir "outputs/iatcfm/scale_l_smoke/${SLURM_JOB_ID}/decoded_open" \
          --offset 0 --limit 1 --seed 1729 --ode_steps 32 --temperature 0.8 \
          --token_temperature 0.8 --cfg_scale 0.3 \
          --whisper_cache __RAFM_WORK__/cache/whisper \
          --reference_text_cache outputs/iatcfm/reference_transcripts/test_other
        ;;
    esac
  '
test -s "outputs/iatcfm/scale_l_smoke/${SLURM_JOB_ID}/rollout_clean/summary.json"
test -s "outputs/iatcfm/scale_l_smoke/${SLURM_JOB_ID}/rollout_other/summary.json"
test -s "outputs/iatcfm/scale_l_smoke/${SLURM_JOB_ID}/decoded_oracle/per_sample_metrics.csv"
test -s "outputs/iatcfm/scale_l_smoke/${SLURM_JOB_ID}/decoded_open/per_sample_metrics.csv"
printf '{"status":"completed","job_id":"%s"}\n' "$SLURM_JOB_ID" \
  > outputs/iatcfm/scale_l_smoke/completed.json.tmp
mv outputs/iatcfm/scale_l_smoke/completed.json.tmp outputs/iatcfm/scale_l_smoke/completed.json
