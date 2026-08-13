# Reproducibility guide

## 1. Prepare software and assets

Install the pinned environment described in the root README. Download the upstream
Flow-SLM-1B-Extended checkpoint to
`checkpoints/flow_slm_1b_extended.bin`. Download LibriSpeech train-clean-100,
dev-clean, test-clean, and test-other under one `LibriSpeech/` directory. Model and
dataset files are deliberately not versioned here.

Populate network-dependent Hugging Face, Mimi, WavLM, Whisper, and Torch caches on a
login or development node before running offline compute jobs. Search the selected
campaign for `HF_HUB_OFFLINE` to confirm its policy.

## 2. Build manifests

First audit the local corpus and create deterministic source CSVs. `TORCH_DATA`
is the directory containing `LibriSpeech/`:

```bash
TORCH_DATA=/path/to/torchaudio
python tools/data/audit_librispeech_v2.py \
  --root "$TORCH_DATA" \
  --output_dir outputs/data_audit \
  --train_size 24682 \
  --valid_size 256

python tools/catcfm/make_fixed_manifests.py \
  --dev-csv outputs/data_audit/selected/dev_256.csv \
  --train-csv outputs/data_audit/selected/train_4096.csv \
  --output-dir data/manifests

python tools/iatcfm/prepare_scale_l_manifests.py \
  --train-source outputs/data_audit/selected/train_4096.csv \
  --test-clean-source outputs/data_audit/selected/test_clean_all_valid.csv \
  --test-other-source outputs/data_audit/selected/test_other_all_valid.csv \
  --audio-root "$TORCH_DATA/LibriSpeech" \
  --output-dir data/manifests
```

The historical filename `train_4096.csv` is retained by the audit tool even when
`--train_size 24682` is used; the file contents and frozen metadata record the actual
24,682-record Scale-L set. Keep generated JSONL files under `data/manifests/`; they
are ignored by Git because they embed site-specific paths. Required campaign inputs
are:

```text
data/manifests/iatcfm_scale_l_train.jsonl       24,682 records
data/manifests/iatcfm_scale_l_metadata.json     status = "frozen"
data/manifests/catcfm_dev_select.jsonl
data/manifests/catcfm_dev_audit.jsonl
```

## 3. Configure one checkout

The repository ships placeholders rather than one lab's absolute paths:

```bash
python portable/configure_rafm.py \
  --project-root "$PWD" \
  --work-root /scratch/$USER/rafm \
  --python "$(command -v python)" \
  --account ACCOUNT \
  --partition-32gpu PARTITION \
  --exclude-nodes optional,node,list
```

This operation edits the templates in place. Use a fresh clone to configure another
cluster. Review the resulting `#SBATCH` directives and run:

```bash
find experiments -type f \( -name '*.sh' -o -name '*.sbatch' \) \
  -exec bash -n {} +
```

## 4. Validate, then launch

Run unit tests first, followed by the single-node smoke campaign:

```bash
PYTHONPATH=. pytest -q tests/test_iatcfm_rollout.py tests/test_tcfm_prefix_boundary.py
sbatch experiments/iatcfm/slurm/scale_l_smoke.sbatch
```

After the smoke job succeeds, submit only one copy of the main campaign:

```bash
sbatch experiments/iatcfm/slurm/scale_l_campaign_32gpu.sbatch
```

It requests four nodes with eight GPUs each. The campaign performs 12 fine-tunes,
18 rollout evaluations, and 2,472 decoded tasks (39,432 generations). Completed
tasks are skipped. Training checkpoints are validated before resume; corrupt `last.pt`
files are isolated; writes and completion markers use atomic rename; each stage retries
up to three times; and `flock` rejects a duplicate campaign.

Completion is certified by:

```bash
jq . outputs/iatcfm/scale_l_campaign_state/completed.json
jq . outputs/iatcfm/scale_l_rollout_summary.json
jq . outputs/iatcfm/scale_l_summary.json
```

The completion marker must report 12 training runs, 18 rollout evaluations, 2,472
decoded tasks, and 39,432 decoded generations. The expected metric ranges are listed
in [`RESULTS.md`](RESULTS.md); use them as a sanity check, not as hard-coded output.

## 5. Optional final supplement

The supplementary campaigns cover gradient-path auditing, K=4, additional decoded
checks, sWUGGY, sBLIMP, and SALMon:

```bash
bash experiments/iatcfm/slurm/submit_final_supplement.sh
```

Inspect that submission script before use because semantic benchmarks require
additional licensed/downloaded assets. Do not resubmit completed training merely to
rerun an evaluation stage.
