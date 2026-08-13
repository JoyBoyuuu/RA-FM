#!/usr/bin/env python
"""Run TWIST speech continuation for a JSONL manifest.

The runner intentionally separates:
  - full_resynthesized: vocoder(prompt units + generated units)
  - continuation: vocoder(generated units only)
  - concat_original: original prompt waveform + generated continuation
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio

# Archived fairseq/textless code still refers to NumPy aliases removed in
# NumPy 1.24. Restore them in this wrapper before importing fairseq.
for _name, _value in (
    ("bool", bool),
    ("int", int),
    ("float", float),
    ("complex", complex),
    ("object", object),
):
    if not hasattr(np, _name):
        setattr(np, _name, _value)


def load_textless_twist(textless_root: Path):
    twist_dir = textless_root / "examples" / "twist"
    for path in (textless_root, twist_dir):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    # The archived mHuBERT checkpoint used by TWIST stores label_rate as 50.0.
    # Some fairseq/OmegaConf combinations reject that value because the config
    # dataclass marks it as int. Allowing float here matches fairseq's dataset
    # path, which already accepts float label rates.
    import fairseq.models.hubert.hubert as hubert_model  # type: ignore
    import fairseq.tasks.hubert_pretraining as hubert_task  # type: ignore

    for cfg_cls in (
        hubert_task.HubertPretrainingConfig,
        hubert_model.HubertConfig,
    ):
        if "label_rate" in getattr(cfg_cls, "__annotations__", {}):
            cfg_cls.__annotations__["label_rate"] = float
        if hasattr(cfg_cls, "__dataclass_fields__") and "label_rate" in cfg_cls.__dataclass_fields__:
            cfg_cls.__dataclass_fields__["label_rate"].type = float

    from speech_lm import build_speech_lm  # type: ignore
    from textless.data.speech_encoder import SpeechEncoder  # type: ignore
    from textless.vocoders.hifigan.vocoder import CodeHiFiGANVocoder  # type: ignore

    return build_speech_lm, SpeechEncoder, CodeHiFiGANVocoder


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_prompt(path: Path, prompt_sec: float, target_sr: int, device: torch.device):
    audio, sr = torchaudio.load(str(path))
    if audio.ndim == 2:
        audio = audio.mean(0)
    if sr != target_sr:
        audio = torchaudio.functional.resample(audio, sr, target_sr)
        sr = target_sr
    prompt_len = int(prompt_sec * sr)
    prompt = audio[:prompt_len].contiguous()
    return prompt.to(device), sr


def save_audio(path: Path, audio: torch.Tensor, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = audio.detach().float().cpu().view(1, -1).clamp(-1.0, 1.0)
    torchaudio.save(str(path), audio, sr)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--textless-root", type=Path, default=Path("__RAFM_WORK__/external/textlesslib"))
    parser.add_argument("--twist-model-name", default="TWIST-350M", choices=["TWIST-350M", "TWIST-1.3B", "TWIST-7B"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-new-tokens", type=int, default=125)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--encoder-device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()

    set_seed(args.seed)
    print(f"[setup] loading textless/TWIST modules from {args.textless_root}", flush=True)
    build_speech_lm, SpeechEncoder, CodeHiFiGANVocoder = load_textless_twist(args.textless_root)

    dense_model, quantizer_model, vocab = "mhubert-base-25hz", "kmeans", 500
    print("[setup] loading SpeechEncoder", flush=True)
    encoder = SpeechEncoder.by_name(
        dense_model_name=dense_model,
        quantizer_model_name=quantizer_model,
        vocab_size=vocab,
        deduplicate=True,
        need_f0=False,
        add_bos_eos=False,
    ).eval()
    print("[setup] loading CodeHiFiGANVocoder", flush=True)
    vocoder = CodeHiFiGANVocoder.by_name(
        dense_model_name=dense_model,
        quantizer_model_name=quantizer_model,
        vocab_size=vocab,
    ).eval()
    print(f"[setup] loading speech LM {args.twist_model_name}", flush=True)
    model = build_speech_lm(args.twist_model_name)

    if torch.cuda.is_available():
        if args.encoder_device == "cuda":
            print("[setup] moving encoder to CUDA", flush=True)
            encoder = encoder.cuda()
        else:
            print("[setup] keeping encoder on CPU", flush=True)
        print("[setup] moving vocoder/model to CUDA", flush=True)
        vocoder = vocoder.cuda()
        model = model.cuda()
    device = next(model.parameters()).device
    encoder_device = next(encoder.parameters()).device
    print(f"[setup] model device={device} encoder device={encoder_device}", flush=True)

    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]
    print(f"[setup] loaded {len(rows)} manifest rows", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "metadata.csv"
    fields = [
        "sample_id",
        "split",
        "utterance_id",
        "seed",
        "model",
        "prompt_duration_sec",
        "prompt_unit_length",
        "generated_unit_length",
        "temperature",
        "top_p",
        "num_new_tokens",
        "full_resynthesized_wav",
        "continuation_wav",
        "concat_original_wav",
        "input_path",
    ]

    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for i, row in enumerate(rows):
            sample_id = row["sample_id"]
            split = row["split"]
            prompt_sec = float(row["prompt_duration_sec"])
            input_path = Path(row["input_path"])

            print(f"[{i + 1}/{len(rows)}] loading prompt {sample_id} from {input_path}", flush=True)
            prompt, sr = load_prompt(input_path, prompt_sec, 16000, encoder_device)
            print(f"[{i + 1}/{len(rows)}] prompt samples={prompt.numel()} sr={sr}", flush=True)

            with torch.inference_mode():
                print(f"[{i + 1}/{len(rows)}] encoding prompt", flush=True)
                input_ids = encoder(prompt)["units"].long().unsqueeze(0).to(device)
                print(f"[{i + 1}/{len(rows)}] prompt units={input_ids.shape[-1]}", flush=True)
                offset = int(model.config.offset)
                print(f"[{i + 1}/{len(rows)}] generating {args.num_new_tokens} tokens", flush=True)
                max_length = int(input_ids.shape[-1] + args.num_new_tokens)
                generated_ids = model.generate(
                    offset + input_ids,
                    max_length=max_length,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    pad_token_id=getattr(model.config, "eos_token_id", None),
                )
                print(f"[{i + 1}/{len(rows)}] generated total units={generated_ids.shape[-1]}", flush=True)
                generated_ids = generated_ids - offset
                continuation_ids = generated_ids[:, input_ids.shape[-1] :]
                print(f"[{i + 1}/{len(rows)}] vocoding full audio", flush=True)
                full_audio = vocoder(generated_ids, dur_prediction=True)
                print(f"[{i + 1}/{len(rows)}] vocoding continuation", flush=True)
                continuation_audio = vocoder(continuation_ids, dur_prediction=True)

            concat_audio = torch.cat([prompt.detach().cpu().float().view(-1), continuation_audio.detach().cpu().float().view(-1)])

            base_dir = args.output_dir / split / sample_id
            full_path = base_dir / "full_resynthesized.wav"
            cont_path = base_dir / "continuation.wav"
            concat_path = base_dir / "concat_original.wav"
            print(f"[{i + 1}/{len(rows)}] saving wav files", flush=True)
            save_audio(full_path, full_audio, sr)
            save_audio(cont_path, continuation_audio, sr)
            save_audio(concat_path, concat_audio, sr)

            writer.writerow(
                {
                    "sample_id": sample_id,
                    "split": split,
                    "utterance_id": row["utterance_id"],
                    "seed": args.seed,
                    "model": args.twist_model_name,
                    "prompt_duration_sec": prompt_sec,
                    "prompt_unit_length": int(input_ids.shape[-1]),
                    "generated_unit_length": int(continuation_ids.shape[-1]),
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "num_new_tokens": args.num_new_tokens,
                    "full_resynthesized_wav": str(full_path),
                    "continuation_wav": str(cont_path),
                    "concat_original_wav": str(concat_path),
                    "input_path": str(input_path),
                }
            )
            f.flush()
            print(f"[{i + 1}/{len(rows)}] wrote {sample_id}", flush=True)

    print(f"Wrote metadata to {summary_path}")


if __name__ == "__main__":
    main()
