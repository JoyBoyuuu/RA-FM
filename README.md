# RA-FM: Rollout Alignment for Flow-Based Speech Continuation

RA-FM trains a Flow-SLM with an auxiliary objective evaluated on the model's own
fixed-step ODE rollout. The objective aligns speech motion, variation, direction,
and the observed-prefix/generated-future boundary while retaining the original
conditional flow-matching objective. It adds no inference-time network.

This repository contains the exact research implementation, smoke tests, evaluation
tools, and restart-safe Slurm campaigns used for the experiments. The implementation
directories retain the historical codename `iatcfm`; in this public repository that
codename refers to RA-FM.

## Relationship to Flow-SLM

The repository preserves the commit history of
[Flow-SLM](https://github.com/jjery2243542/flow-slm). Flow-SLM supplies the speech
language model, conditional flow head, Mimi codec interface, and standard inference
path. RA-FM changes training by differentiating a speech-dynamics loss through the
same Euler/CFG rollout used for evaluation. See [the method description](docs/METHOD.md)
and the archived [upstream README](docs/FLOW_SLM_UPSTREAM.md).

## Installation

Python 3.10, CUDA-capable PyTorch, `ffmpeg`, and `libsndfile` are expected. Slurm
campaigns additionally require `jq`, `flock` (util-linux), `sbatch`, and `srun`.
The reproduced environment used PyTorch 2.6.0 with CUDA 12.4.

With Conda:

```bash
git clone https://github.com/JoyBoyuuu/RA-FM.git
cd RA-FM
bash portable/bootstrap_environment.sh
conda activate tcfm
```

Without Conda, create a Python 3.10 virtual environment and install the same pins:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r portable/requirements-core.txt
```

Run the CPU-level implementation checks before scheduling training:

```bash
PYTHONPATH=. pytest -q tests/test_iatcfm_rollout.py tests/test_tcfm_prefix_boundary.py
```

## Required external assets

The repository intentionally excludes model weights, generated audio, caches, and
licensed datasets. Reproduction requires:

- the Flow-SLM-1B-Extended checkpoint linked by the upstream project;
- LibriSpeech train-clean-100 and the evaluation splits expected by the manifest
  preparation scripts;
- Mimi and Hugging Face model caches populated before using offline cluster jobs;
- SALMon/ZeroSpeech assets only when reproducing semantic guardrails.

Paths, preparation commands, frozen split sizes, and output checks are documented in
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## 32-GPU reproduction

The checked-in Slurm files are portable templates. Configure a fresh checkout once:

```bash
python portable/configure_rafm.py \
  --project-root "$PWD" \
  --work-root /path/to/work/$USER \
  --python "$(command -v python)" \
  --account YOUR_SLURM_ACCOUNT \
  --partition-32gpu YOUR_32GPU_PARTITION
```

Then run a smoke test before the main campaign:

```bash
sbatch experiments/iatcfm/slurm/scale_l_smoke.sbatch
sbatch experiments/iatcfm/slurm/scale_l_campaign_32gpu.sbatch
```

The Scale-L campaign trains FULL-CFM, FULL-TCFM, RA-FM K=2, and the K=8
mechanism ablation for three seeds (12 runs, 20,000 updates each), followed by
matched rollout and decoded evaluation. Stages resume completed work, validate
checkpoints, retry transient failures, use atomic completion markers, and prevent
duplicate campaigns with `flock`.

## Results

RA-FM K=2 is the balanced primary setting: it consistently improves decoded motion,
variation, energy movement, and boundary continuity relative to matched FULL-TCFM,
while remaining near-neutral on WavLM speaker similarity. K=4 and K=8 show a larger
monotonic mechanism effect but a growing acoustic/speaker tradeoff. Exact values and
claim boundaries are in [`docs/RESULTS.md`](docs/RESULTS.md).

## Citation

Please cite Flow-SLM when using this code:

```bibtex
@article{chou2025flow,
  title={Flow-SLM: Joint Learning of Linguistic and Acoustic Information for Spoken Language Modeling},
  author={Chou, Ju-Chieh and Zhou, Jiawei and Livescu, Karen},
  journal={arXiv preprint arXiv:2508.09350},
  year={2025}
}
```

The RA-FM paper citation will be added after publication. See [NOTICE.md](NOTICE.md)
for attribution and licensing constraints.
