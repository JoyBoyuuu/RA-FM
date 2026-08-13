#!/usr/bin/env python
"""Debug TWIST/textless SpeechEncoder stages on a single prompt."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio

for _name, _value in (
    ("bool", bool),
    ("int", int),
    ("float", float),
    ("complex", complex),
    ("object", object),
):
    if not hasattr(np, _name):
        setattr(np, _name, _value)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", type=Path, required=True)
    parser.add_argument("--prompt-duration-sec", type=float, default=3.0)
    parser.add_argument("--textless-root", type=Path, default=Path("__RAFM_WORK__/external/textlesslib"))
    parser.add_argument("--encoder-device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()

    twist_dir = args.textless_root / "examples" / "twist"
    for path in (args.textless_root, twist_dir):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    from textless import dispatch_dense_model, dispatch_quantizer  # type: ignore

    log("loading audio")
    wav, sr = torchaudio.load(str(args.input_file))
    wav = wav.mean(0) if wav.ndim == 2 else wav
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
        sr = 16000
    wav = wav[: int(args.prompt_duration_sec * sr)].contiguous()
    log(f"audio samples={wav.numel()} sr={sr}")

    log("loading dense HuBERT model")
    dense_model = dispatch_dense_model("mhubert-base-25hz")
    log("loading kmeans quantizer")
    quantizer = dispatch_quantizer("mhubert-base-25hz", "kmeans", 500)

    if torch.cuda.is_available() and args.encoder_device == "cuda":
        log("moving dense model to CUDA")
        dense_model = dense_model.cuda()
        log("moving quantizer to CUDA")
        quantizer = quantizer.cuda()
        wav = wav.cuda()
    else:
        log("keeping dense model and quantizer on CPU")

    with torch.inference_mode():
        log("running dense feature extraction")
        dense = dense_model(wav)
        log(f"dense shape={tuple(dense.shape)} device={dense.device} dtype={dense.dtype}")
        log("running kmeans quantizer")
        units = quantizer(dense)
        log(f"units shape={tuple(units.shape)} device={units.device} dtype={units.dtype}")

    log("debug encoder finished")


if __name__ == "__main__":
    main()
