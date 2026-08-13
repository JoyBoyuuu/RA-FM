#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ENV_NAME=${ENV_NAME:-tcfm}
CONDA_EXE=${CONDA_EXE:-conda}
CUDA_WHEEL=${CUDA_WHEEL:-cu124}

"$CONDA_EXE" env create --name "$ENV_NAME" --file "$ROOT/portable/environment.yml" || \
  "$CONDA_EXE" env update --name "$ENV_NAME" --file "$ROOT/portable/environment.yml"

"$CONDA_EXE" run --no-capture-output -n "$ENV_NAME" python -m pip install \
  torch==2.6.0 torchaudio==2.6.0 \
  --index-url "https://download.pytorch.org/whl/$CUDA_WHEEL"
"$CONDA_EXE" run --no-capture-output -n "$ENV_NAME" python -m pip install \
  -r "$ROOT/portable/requirements-core.txt"

if [[ ${INSTALL_EMOTION2VEC:-0} == 1 ]]; then
  "$CONDA_EXE" run --no-capture-output -n "$ENV_NAME" python -m pip install \
    funasr==1.3.29 modelscope==1.38.1
fi

"$CONDA_EXE" run --no-capture-output -n "$ENV_NAME" python -c \
  'import torch, torchaudio, transformers; print("torch", torch.__version__); print("torchaudio", torchaudio.__version__); print("transformers", transformers.__version__); print("torch CUDA", torch.version.cuda); print("CUDA available", torch.cuda.is_available())'
