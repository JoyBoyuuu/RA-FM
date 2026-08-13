#!/usr/bin/env python3
"""GPU-only architecture and gradient audit for full Flow-SLM family A."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import munch
import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.functional as AF
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from endpoint_losses import prefix_anchored_trajectory_loss
from tcfm_utils import flow_endpoint_from_velocity, masked_mse, sample_flow_path
from trainer import LanguageModeling
from tools.catcfm.module_groups import (
    assert_exact_trainable_coverage,
    configure_full_flowslm_trainable,
    group_parameter_counts,
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_spec(tensor):
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "device": str(tensor.device)}


def module_stats(module):
    parameters = list(module.parameters())
    return {
        "type": type(module).__name__,
        "parameters": sum(p.numel() for p in parameters),
        "trainable": sum(p.numel() for p in parameters if p.requires_grad),
        "parameter_bytes": sum(p.numel() * p.element_size() for p in parameters),
    }


def first_audio(manifest: Path, root: Path, sample_rate: int, seconds: float):
    with manifest.open(newline="") as handle:
        row = next(csv.DictReader(handle))
    waveform, source_rate = torchaudio.load(root / row["path"])
    waveform = waveform.mean(0)
    if source_rate != sample_rate:
        waveform = AF.resample(waveform, source_rate, sample_rate)
    samples = round(seconds * sample_rate)
    if waveform.numel() < samples:
        raise RuntimeError("audit utterance is too short")
    return row["utt_id"], waveform[:samples].unsqueeze(0)


def semantic_ce(logits, tokens, mask, future_heads):
    chunks = torch.chunk(logits, future_heads, dim=-1)
    length = chunks[0].shape[1]
    valid = mask[:, :length].float()
    numerator = logits.new_tensor(0.0, dtype=torch.float32)
    for offset, chunk in enumerate(chunks):
        target = tokens[:, offset : offset + length, 0]
        loss = F.cross_entropy(chunk.float().transpose(1, 2), target, reduction="none")
        numerator = numerator + (loss * valid).sum()
    return numerator / (valid.sum().clamp_min(1) * future_heads)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("model audit must execute through Slurm on a GPU")
    with args.config.open() as handle:
        conf = munch.munchify(yaml.safe_load(handle))
    model_args = type("Args", (), {"ignore_eos": False, "use_k_future_tokens": 4})()
    model = LanguageModeling(model_args, conf)
    payload = torch.load(args.checkpoint, map_location="cpu")
    state = payload["state_dict"] if "epoch" in payload else payload
    missing, unexpected = model.load_state_dict(state, strict=False)
    groups = configure_full_flowslm_trainable(model)
    assert_exact_trainable_coverage(model, groups)
    model.gslm_pipeline.decoder.gradient_checkpointing = True
    model.gslm_pipeline.decoder.output_proj.grad_checkpointing = True
    device = torch.device("cuda")
    model = model.to(device).to(torch.bfloat16).train()
    model.gslm_pipeline.ssl_model.eval()
    torch.cuda.reset_peak_memory_stats()
    utt_id, waveforms = first_audio(args.manifest, args.audio_root, int(conf.data.sr), 8.0)
    waveforms = waveforms.to(device=device, dtype=torch.bfloat16)
    lengths = torch.ones(1, device=device)
    outputs = model.gslm_pipeline(waveforms, lengths)
    z, clean, padding_mask, token_logits, tokens, token_mask = outputs
    prefix_frames = round(3.0 * 12.5 / int(conf.model.reduction_factor))
    end = min(clean.shape[1], prefix_frames + round(5.0 * 12.5 / int(conf.model.reduction_factor)))
    target = clean[:, prefix_frames:end]
    condition = z[:, prefix_frames:end]
    valid = padding_mask[:, prefix_frames:end, 0].bool()
    prefix = clean[:, prefix_frames - 2 : prefix_frames]
    generator = torch.Generator(device=device).manual_seed(9127)
    x0, tau, x_tau, velocity_target = sample_flow_path(
        target, float(conf.optimizer.sigma_min), str(conf.optimizer.t_dist), generator
    )
    velocity = model.loss_fn.net(x_tau, tau, condition)
    cfm = masked_mse(velocity, velocity_target, valid)
    endpoint = flow_endpoint_from_velocity(x_tau, tau, velocity, x0, float(conf.optimizer.sigma_min))
    temporal = prefix_anchored_trajectory_loss(endpoint, target, valid, prefix)
    semantic = semantic_ce(token_logits, tokens, token_mask, int(conf.model.extra_future_tokens))
    # Force one valid unconditional path so the CFG embedding is explicitly audited.
    null_condition = model.loss_fn.null_emb.weight.view(1, 1, -1).expand_as(condition)
    cfg_probe = model.loss_fn.net(x_tau[:, :1], tau[:, :1], null_condition[:, :1]).square().mean()
    total = semantic + cfm + 0.1 * temporal["transition"] + 0.1 * temporal["boundary"] + 1e-4 * cfg_probe
    total.backward()
    grad_report = {}
    for name, parameters in groups.items():
        with_grad = [p for p in parameters if p.grad is not None]
        norm_sq = sum(float(p.grad.detach().float().square().sum()) for p in with_grad)
        grad_report[name] = {
            "parameters": sum(p.numel() for p in parameters),
            "tensors": len(parameters),
            "tensors_with_grad": len(with_grad),
            "grad_norm": norm_sq ** 0.5,
            "passed": bool(with_grad and norm_sq > 0),
        }
    mimi = model.gslm_pipeline.ssl_model.model
    quantizer = mimi.quantizer
    architecture = {
        "flowslm": {
            "pipeline": module_stats(model.gslm_pipeline),
            "input_projection": module_stats(model.gslm_pipeline.decoder.input_proj),
            "transformer": module_stats(model.gslm_pipeline.decoder.decoder),
            "transformer_layers": len(model.gslm_pipeline.decoder.decoder.layers),
            "semantic_embedding": module_stats(model.gslm_pipeline.token_embed),
            "semantic_head": module_stats(model.gslm_pipeline.decoder.aux_output_proj),
            "flowhead": module_stats(model.gslm_pipeline.decoder.output_proj),
            "cfg_embedding": module_stats(model.loss_fn.null_emb),
        },
        "mimi": {
            "whole": module_stats(mimi),
            "waveform_encoder": module_stats(mimi.encoder),
            "encoder_transformer": module_stats(mimi.encoder_transformer),
            "downsample_pre_rvq": module_stats(mimi.downsample),
            "quantizer": module_stats(quantizer),
            "semantic_rvq": module_stats(quantizer.semantic_residual_vector_quantizer),
            "acoustic_rvq": module_stats(quantizer.acoustic_residual_vector_quantizer),
            "upsample_post_rvq": module_stats(mimi.upsample),
            "decoder_transformer": module_stats(mimi.decoder_transformer),
            "convolutional_decoder": module_stats(mimi.decoder),
            "num_semantic_quantizers": int(quantizer.num_semantic_quantizers),
            "max_num_quantizers": int(quantizer.max_num_quantizers),
        },
    }
    report = {
        "status": "passed" if all(row["passed"] for row in grad_report.values()) else "failed",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "config": str(args.config.resolve()),
        "config_sha256": file_sha256(args.config),
        "utterance": utt_id,
        "interfaces": {
            "waveform": tensor_spec(waveforms),
            "flowslm_condition_z": tensor_spec(z),
            "cfm_target_normalized_pre_rvq": tensor_spec(clean),
            "future_condition": tensor_spec(condition),
            "future_target": tensor_spec(target),
            "semantic_logits": tensor_spec(token_logits),
            "semantic_labels": tensor_spec(tokens),
            "flow_velocity": tensor_spec(velocity),
            "flow_endpoint": tensor_spec(endpoint),
        },
        "losses": {
            "semantic": float(semantic.detach()), "cfm": float(cfm.detach()),
            "transition": float(temporal["transition"].detach()),
            "boundary": float(temporal["boundary"].detach()),
            "cfg_probe": float(cfg_probe.detach()), "total": float(total.detach()),
        },
        "trainable_parameter_counts": group_parameter_counts(groups),
        "gradients": grad_report,
        "architecture": architecture,
        "memory": {
            "allocated_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        },
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        },
        "load_missing": list(missing), "load_unexpected": list(unexpected),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if report["status"] != "passed":
        raise RuntimeError("one or more required full Flow-SLM groups received no gradient")


if __name__ == "__main__":
    main()
