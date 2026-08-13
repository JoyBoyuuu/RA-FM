"""Validate that a resumable PyTorch training checkpoint is complete."""

import argparse
import math
from pathlib import Path

import torch


def nonfinite_tensor_paths(value, prefix="payload"):
    invalid = []
    if torch.is_tensor(value):
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            invalid.append(prefix)
    elif isinstance(value, float) and not math.isfinite(value):
        invalid.append(prefix)
    elif isinstance(value, dict):
        for key, item in value.items():
            invalid.extend(nonfinite_tensor_paths(item, f"{prefix}.{key}"))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            invalid.extend(nonfinite_tensor_paths(item, f"{prefix}[{index}]"))
    return invalid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError("checkpoint payload is not a dictionary")
    if payload.get("inference_only", False):
        raise ValueError("checkpoint is inference-only and cannot be resumed")
    if "step" not in payload:
        raise KeyError("checkpoint has no training step")
    if "optimizer_state" not in payload:
        raise KeyError("checkpoint has no optimizer state")
    invalid = nonfinite_tensor_paths(
        {
            "model_trainable_state": payload.get("model_trainable_state"),
            "optimizer_state": payload.get("optimizer_state"),
            "history": payload.get("history"),
        }
    )
    if invalid:
        preview = ", ".join(invalid[:8])
        raise FloatingPointError(
            f"checkpoint contains non-finite tensors ({len(invalid)}): {preview}"
        )
    print(f"valid resumable checkpoint: {args.checkpoint} step={payload['step']}")


if __name__ == "__main__":
    main()
