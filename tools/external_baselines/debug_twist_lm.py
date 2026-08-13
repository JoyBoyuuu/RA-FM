#!/usr/bin/env python3
"""Isolated TWIST causal-LM runtime test.

This script does not load the speech encoder, textless tokenizer, vocoder, or
audio files. The last completed stage identifies where execution stalls.
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, TypeVar

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM

T = TypeVar("T")


def log(message: str) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def cuda_summary() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"available": False}

    return {
        "available": True,
        "device_count": torch.cuda.device_count(),
        "device_name": torch.cuda.get_device_name(0),
        "allocated_mib": round(torch.cuda.memory_allocated(0) / 1024**2, 2),
        "reserved_mib": round(torch.cuda.memory_reserved(0) / 1024**2, 2),
        "max_allocated_mib": round(torch.cuda.max_memory_allocated(0) / 1024**2, 2),
    }


def timed_stage(name: str, function: Callable[[], T]) -> tuple[T, float]:
    log(f"BEGIN {name}")
    start = time.monotonic()
    result = function()
    cuda_sync()
    elapsed = time.monotonic() - start
    log(f"END {name}: {elapsed:.3f} seconds")
    log(f"CUDA after {name}: {json.dumps(cuda_summary())}")
    return result, elapsed


def build_synthetic_input(
    vocab_size: int,
    prompt_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if vocab_size <= 0:
        raise ValueError(f"Invalid vocab_size={vocab_size}")

    start_id = 10 if vocab_size > prompt_length + 10 else 0
    token_ids = (
        torch.arange(start_id, start_id + prompt_length, dtype=torch.long) % vocab_size
    ).unsqueeze(0)
    attention_mask = torch.ones_like(token_ids)
    return token_ids.to(device), attention_mask.to(device)


def manual_greedy_generation(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    new_tokens: int,
) -> torch.Tensor:
    generated = input_ids
    current_mask = attention_mask
    past_key_values = None
    step_input = input_ids

    with torch.inference_mode():
        for step in range(new_tokens):
            outputs = model(
                input_ids=step_input,
                attention_mask=current_mask,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
            )
            next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=-1)
            current_mask = torch.cat(
                [
                    current_mask,
                    torch.ones(
                        (current_mask.size(0), 1),
                        dtype=current_mask.dtype,
                        device=current_mask.device,
                    ),
                ],
                dim=-1,
            )
            past_key_values = outputs.past_key_values
            step_input = next_token
            cuda_sync()
            log(f"manual generation step {step + 1}/{new_tokens}: token={next_token.item()}")

    return generated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prompt-length", type=int, default=60)
    parser.add_argument("--new-tokens", type=int, default=5)
    parser.add_argument("--dtype", choices=("float32", "float16"), default="float16")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--traceback-after", type=int, default=300)
    parser.add_argument("--result-json", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.model_dir = args.model_dir.resolve()

    faulthandler.enable()
    faulthandler.dump_traceback_later(args.traceback_after, repeat=True)

    log("TWIST isolated LM diagnostic started")
    log(f"hostname={platform.node()}")
    log(f"python={sys.version.replace(os.linesep, ' ')}")
    log(f"torch={torch.__version__}")
    log(f"transformers={transformers.__version__}")
    log(f"cuda_runtime={torch.version.cuda}")
    log(f"model_dir={args.model_dir}")
    log(f"initial CUDA state={json.dumps(cuda_summary())}")

    if not args.model_dir.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {args.model_dir}")

    load_kwargs = {
        "local_files_only": True,
        "trust_remote_code": args.trust_remote_code,
    }

    config, config_seconds = timed_stage(
        "STAGE 1: load config",
        lambda: AutoConfig.from_pretrained(args.model_dir, **load_kwargs),
    )

    vocab_size = int(config.vocab_size)
    log(f"config_class={type(config).__name__}")
    log(f"model_type={getattr(config, 'model_type', None)}")
    log(f"architectures={getattr(config, 'architectures', None)}")
    log(f"vocab_size={vocab_size}")
    log(f"pad_token_id={getattr(config, 'pad_token_id', None)}")
    log(f"eos_token_id={getattr(config, 'eos_token_id', None)}")

    model, cpu_load_seconds = timed_stage(
        "STAGE 2: load model on CPU",
        lambda: AutoModelForCausalLM.from_pretrained(args.model_dir, **load_kwargs),
    )
    model.eval()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    log(f"model_class={type(model).__name__}")
    log(f"parameters={parameter_count:,}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available inside the Slurm job")

    device = torch.device("cuda:0")
    target_dtype = torch.float16 if args.dtype == "float16" else torch.float32

    def move_model() -> torch.nn.Module:
        moved = model.to(device=device, dtype=target_dtype)
        moved.eval()
        return moved

    model, cuda_move_seconds = timed_stage(
        f"STAGE 3: move model to CUDA as {args.dtype}",
        move_model,
    )

    input_ids, attention_mask = build_synthetic_input(
        vocab_size=vocab_size,
        prompt_length=args.prompt_length,
        device=device,
    )
    log(f"synthetic_input_shape={tuple(input_ids.shape)}")
    log(f"synthetic_input_ids={input_ids[0].tolist()}")

    def run_forward():
        with torch.inference_mode():
            return model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True,
                return_dict=True,
            )

    forward_output, forward_seconds = timed_stage(
        "STAGE 4: single CUDA forward",
        run_forward,
    )
    log(f"logits_shape={tuple(forward_output.logits.shape)}")
    log(f"past_key_values_present={forward_output.past_key_values is not None}")

    manual_output, manual_seconds = timed_stage(
        "STAGE 5: manual greedy KV-cache generation",
        lambda: manual_greedy_generation(
            model=model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            new_tokens=args.new_tokens,
        ),
    )
    log(f"manual_output_shape={tuple(manual_output.shape)}")
    log(f"manual_new_ids={manual_output[0, args.prompt_length:].tolist()}")

    pad_token_id = getattr(config, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(config, "eos_token_id", None)
    if pad_token_id is None:
        pad_token_id = 0

    def run_hf_generate():
        with torch.inference_mode():
            return model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=args.new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_token_id,
            )

    generated, generate_seconds = timed_stage(
        "STAGE 6: Hugging Face generate",
        run_hf_generate,
    )
    log(f"generate_output_shape={tuple(generated.shape)}")
    log(f"generate_new_ids={generated[0, args.prompt_length:].tolist()}")

    result = {
        "success": True,
        "model_dir": str(args.model_dir),
        "model_class": type(model).__name__,
        "config_class": type(config).__name__,
        "parameter_count": parameter_count,
        "vocab_size": vocab_size,
        "prompt_length": args.prompt_length,
        "new_tokens": args.new_tokens,
        "dtype": args.dtype,
        "manual_output_length": int(manual_output.shape[-1]),
        "generate_output_length": int(generated.shape[-1]),
        "timing_seconds": {
            "config": config_seconds,
            "cpu_model_load": cpu_load_seconds,
            "cuda_move": cuda_move_seconds,
            "forward": forward_seconds,
            "manual_generation": manual_seconds,
            "hf_generate": generate_seconds,
        },
        "cuda": cuda_summary(),
    }

    log("RESULT")
    log(json.dumps(result, indent=2))

    if args.result_json is not None:
        args.result_json.parent.mkdir(parents=True, exist_ok=True)
        args.result_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        log(f"result_json={args.result_json}")

    faulthandler.cancel_dump_traceback_later()
    log("TWIST isolated LM diagnostic completed successfully")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        log("TWIST isolated LM diagnostic failed")
        traceback.print_exc()
        raise
