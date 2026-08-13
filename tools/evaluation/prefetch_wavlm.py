"""Serialize and validate the TorchAudio WavLM cache before parallel jobs."""

import argparse
import fcntl
import os
from pathlib import Path

import torch
import torchaudio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_root", type=Path, required=True)
    args = parser.parse_args()

    torch_home = args.cache_root.resolve()
    os.environ["TORCH_HOME"] = str(torch_home)
    checkpoint = torch_home / "hub" / "checkpoints" / torchaudio.pipelines.WAVLM_BASE._path
    lock_path = checkpoint.with_suffix(checkpoint.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        model = torchaudio.pipelines.WAVLM_BASE.get_model()
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        if not checkpoint.is_file() or checkpoint.stat().st_size < 100_000_000:
            raise RuntimeError(f"WavLM cache is missing or truncated: {checkpoint}")
        del model

    print(
        f"validated WavLM cache={checkpoint} bytes={checkpoint.stat().st_size} "
        f"parameters={parameter_count} torch={torch.__version__}",
        flush=True,
    )


if __name__ == "__main__":
    main()
