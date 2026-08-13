"""Waveform-based Family-A trainer for FULL-CFM/TCFM/S2/S2BS.

Unlike cached FlowHead training, every full-system run preserves the graph
through the complete Flow-SLM. Mimi stays frozen. Selective systems use a
frozen FULL-TCFM control and the exact native 16-codebook Mimi projection.
"""

import argparse
import contextlib
import copy
import csv
import datetime
import hashlib
import json
import math
import os
import platform
import random
import sys
from pathlib import Path

import munch
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.functional as AF
import yaml
from torch.utils.data import Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from endpoint_losses import prefix_anchored_trajectory_loss
from tools.catcfm.codec_modules import (
    codebook_embedding,
    configure_codec_groups,
)
from tools.catcfm.codec_objectives import codec_reconstruction_losses
from tools.disttcfm.descriptors import deterministic_projection
from tools.pctcfm.descriptors import projected_descriptors
from tools.pctcfm.objectives import distribution_match
from tools.pctcfm.rvq import MimiRVQAdapter
from tools.pctcfm.spc import selective_projection_and_losses
from tools.iatcfm.rollout import (
    choose_rollout_steps,
    euler_rollout,
    parse_step_choices,
    rollout_temporal_losses,
)
from tcfm_utils import flow_endpoint_from_velocity, masked_mse, sample_flow_path, save_json, set_seed
from trainer import LanguageModeling


class ManifestAudioDataset(Dataset):
    def __init__(self, manifest, audio_root, sample_rate, duration_sec, limit=None):
        manifest = Path(manifest)
        with manifest.open(newline="") as handle:
            if manifest.suffix == ".jsonl":
                rows = [json.loads(line) for line in handle if line.strip()]
            else:
                rows = list(csv.DictReader(handle))
        if limit is not None and limit > 0:
            rows = rows[:limit]
        self.rows = rows
        self.audio_root = Path(audio_root)
        self.sample_rate = sample_rate
        self.num_samples = int(round(sample_rate * duration_sec))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = self.audio_root / row["path"]
        waveform, sample_rate = torchaudio.load(path)
        waveform = waveform.mean(dim=0)
        if sample_rate != self.sample_rate:
            waveform = AF.resample(waveform, sample_rate, self.sample_rate)
        if waveform.numel() < self.num_samples:
            raise ValueError(f"manifest row is shorter than the requested segment: {path}")
        return row.get("utt_id", path.stem), waveform[: self.num_samples]


class MatchedAudioBatchStream:
    def __init__(self, dataset, batch_size, seed):
        self.dataset = dataset
        self.batch_size = batch_size
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(seed)
        self.order = torch.empty(0, dtype=torch.long)
        self.position = 0

    def _new_epoch(self):
        self.order = torch.randperm(len(self.dataset), generator=self.generator)
        self.position = 0

    def next(self):
        if self.position >= len(self.order):
            self._new_epoch()
        end = min(self.position + self.batch_size, len(self.order))
        indices = self.order[self.position:end].tolist()
        self.position = end
        records = [self.dataset[index] for index in indices]
        return [record[0] for record in records], torch.stack([record[1] for record in records])

    def state_dict(self):
        return {
            "generator_state": self.generator.get_state(),
            "order": self.order,
            "position": self.position,
            "batch_size": self.batch_size,
        }

    def load_state_dict(self, state):
        if int(state["batch_size"]) != self.batch_size:
            raise ValueError("resume batch size does not match")
        self.generator.set_state(state["generator_state"])
        self.order = state["order"]
        self.position = int(state["position"])


def load_conf(path):
    with open(path) as handle:
        return munch.munchify(yaml.safe_load(handle))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_model(checkpoint, config):
    conf = load_conf(config)
    model_args = type("Args", (), {"ignore_eos": False, "use_k_future_tokens": 4})()
    model = LanguageModeling(model_args, conf)
    state = torch.load(checkpoint, map_location="cpu")
    if "epoch" in state:
        state = state["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"base checkpoint missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    return model, conf


def configure_trainable_modules(
    model, transformer_blocks, train_semantic_predictor, trainable_scope="partial"
):
    for parameter in model.parameters():
        parameter.requires_grad = False

    flowhead = model.gslm_pipeline.decoder.output_proj
    for parameter in flowhead.parameters():
        parameter.requires_grad = True

    layers = model.gslm_pipeline.decoder.decoder.layers
    if transformer_blocks < 0 or transformer_blocks > len(layers):
        raise ValueError(f"transformer_blocks must be in [0, {len(layers)}]")
    selected_layers = list(layers[-transformer_blocks:]) if transformer_blocks else []
    for layer in selected_layers:
        for parameter in layer.parameters():
            parameter.requires_grad = True
    transformer_parameters = [
        parameter for layer in selected_layers for parameter in layer.parameters()
    ]
    if transformer_blocks == len(layers):
        for parameter in model.gslm_pipeline.decoder.decoder.norm.parameters():
            parameter.requires_grad = True
            transformer_parameters.append(parameter)

    semantic_predictor = model.gslm_pipeline.decoder.aux_output_proj
    if train_semantic_predictor:
        for parameter in semantic_predictor.parameters():
            parameter.requires_grad = True

    groups = {
        "flowhead": list(flowhead.parameters()),
        "transformer": transformer_parameters,
        "semantic_predictor": (
            list(semantic_predictor.parameters()) if train_semantic_predictor else []
        ),
    }
    if trainable_scope == "full_flow_slm":
        if transformer_blocks != len(layers) or not train_semantic_predictor:
            raise ValueError(
                "full_flow_slm requires every Transformer layer and the semantic predictor"
            )
        pipeline = model.gslm_pipeline
        groups["continuous_input_projection"] = list(pipeline.decoder.input_proj.parameters())
        groups["semantic_embeddings"] = list(pipeline.embed.parameters()) + list(
            pipeline.token_embed.parameters()
        )
        groups["cfg_embedding"] = list(model.loss_fn.null_emb.parameters())
        for parameters in groups.values():
            for parameter in parameters:
                parameter.requires_grad = True
    elif trainable_scope != "partial":
        raise ValueError(f"unsupported trainable_scope: {trainable_scope}")

    # Catch both accidental overlap and future unclassified trainable modules.
    identifiers = [id(parameter) for values in groups.values() for parameter in values]
    if len(identifiers) != len(set(identifiers)):
        raise AssertionError("optimizer module groups overlap")
    grouped = set(identifiers)
    ungrouped = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and id(parameter) not in grouped
    ]
    if ungrouped:
        raise AssertionError(f"trainable parameters missing optimizer group: {ungrouped[:8]}")
    return groups


def parameter_counts(model, groups):
    total = sum(parameter.numel() for parameter in model.parameters())
    counts = {
        name: sum(parameter.numel() for parameter in parameters)
        for name, parameters in groups.items()
    }
    counts["trainable"] = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    counts["total"] = total
    counts["trainable_percentage"] = 100.0 * counts["trainable"] / max(total, 1)
    return counts


def load_codec_warmup(student, mode, checkpoint):
    """Enable the requested Mimi groups and restore a gate-passed warm-up."""
    mimi = student.gslm_pipeline.ssl_model.model
    groups = configure_codec_groups(mimi, mode, 15)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    saved_mode = payload.get("args", {}).get("mode")
    if saved_mode != mode:
        raise ValueError(
            f"codec warm-up mode mismatch: requested={mode} checkpoint={saved_mode}"
        )
    if int(payload.get("step", 0)) < 1000:
        raise ValueError("joint training requires a completed 1k codec warm-up")
    state = payload.get("model_trainable_state")
    if not state:
        raise ValueError("codec warm-up has no model_trainable_state")
    _, unexpected = mimi.load_state_dict(state, strict=False)
    if unexpected:
        raise ValueError(f"unexpected codec warm-up keys: {unexpected[:8]}")
    current = mimi.state_dict()
    invalid = [
        name for name, value in state.items()
        if name not in current
        or not bool(torch.isfinite(value).all())
        or not torch.equal(current[name].cpu(), value.cpu())
    ]
    if invalid:
        raise ValueError(f"codec warm-up failed exact finite restore: {invalid[:8]}")
    acoustic = mimi.quantizer.acoustic_residual_vector_quantizer
    initial_codebooks = [
        codebook_embedding(layer.codebook).detach().clone()
        for layer in acoustic.layers[:15]
    ]
    return groups, initial_codebooks, int(payload["step"])


def semantic_losses(student_logits, teacher_logits, tokens, mask, future_tokens):
    chunks = torch.chunk(student_logits, future_tokens, dim=-1)
    teacher_chunks = torch.chunk(teacher_logits, future_tokens, dim=-1) if teacher_logits is not None else None
    length = chunks[0].shape[1]
    mask = mask[:, :length].to(dtype=student_logits.dtype)
    ce_total = student_logits.new_tensor(0.0)
    kl_total = student_logits.new_tensor(0.0)
    denominator = mask.sum().clamp_min(1.0) * future_tokens
    for offset, logits in enumerate(chunks):
        target = tokens[:, offset : offset + length, 0]
        ce = F.cross_entropy(logits.float().transpose(1, 2), target, reduction="none")
        ce_total = ce_total + (ce * mask).sum()
        if teacher_chunks is not None:
            teacher_prob = teacher_chunks[offset].float().softmax(dim=-1)
            kl = F.kl_div(
                logits.float().log_softmax(dim=-1), teacher_prob, reduction="none"
            ).sum(dim=-1)
            kl_total = kl_total + (kl * mask).sum()
    return ce_total / denominator, kl_total / denominator


def acoustic_losses(model, outputs, args, flow_generator):
    z, clean, padding_mask, token_logits, tokens, token_mask = outputs
    total_frames = clean.shape[1]
    prefix_frames = int(round(total_frames * args.prefix_sec / (args.prefix_sec + args.future_sec)))
    prefix_frames = max(2, min(prefix_frames, total_frames - 1))
    end_frame = min(total_frames, prefix_frames + int(round(total_frames * args.future_sec / (args.prefix_sec + args.future_sec))))
    future_z = z[:, prefix_frames:end_frame]
    conditional_z = future_z
    future_clean = clean[:, prefix_frames:end_frame]
    future_mask = padding_mask[:, prefix_frames:end_frame, 0].bool()
    prefix_last_two = clean[:, prefix_frames - 2 : prefix_frames]

    # Match original FlowLoss classifier-free conditioning behavior.  This is
    # intentionally disabled by model.eval() in validation.
    if model.training and args.cfg_dropout_prob > 0:
        sampled = torch.rand(
            future_z.shape[:2],
            device=future_z.device,
            dtype=future_z.dtype,
            generator=flow_generator,
        ) < args.cfg_dropout_prob
        null = model.loss_fn.null_emb.weight.to(future_z).view(1, 1, -1)
        future_z = torch.where(sampled.unsqueeze(-1), null, future_z)

    x0, tau, x_tau, target_velocity = sample_flow_path(
        future_clean,
        float(model.conf.optimizer.sigma_min),
        str(model.conf.optimizer.t_dist),
        flow_generator,
    )
    velocity = model.loss_fn.net(x_tau, tau, future_z)
    cfm = masked_mse(velocity, target_velocity, future_mask)
    endpoint = flow_endpoint_from_velocity(
        x_tau, tau, velocity, x0, float(model.conf.optimizer.sigma_min)
    )
    trajectory = prefix_anchored_trajectory_loss(
        endpoint,
        future_clean,
        future_mask,
        prefix_last_two,
        boundary_frames=args.boundary_frames,
        curvature_weight=args.curvature_weight,
        direction_weight=args.direction_weight,
    )
    losses = {
        "cfm": cfm,
        "trajectory": trajectory["transition"],
        "boundary": trajectory["boundary"],
        "endpoint_mse": masked_mse(endpoint, future_clean, future_mask),
        **trajectory,
    }
    context = {
        "x0": x0, "tau": tau, "x_tau": x_tau, "endpoint": endpoint,
        "target": future_clean, "mask": future_mask, "prefix": prefix_last_two,
        "condition": conditional_z,
        "prefix_frames": prefix_frames, "end_frame": end_frame,
    }
    return losses, (token_logits, tokens, token_mask), context


def selective_losses(student, control, adapter, projection, stats, control_outputs, context, args):
    start, end = context["prefix_frames"], context["end_frame"]
    control_z = control_outputs[0][:, start:end]
    with torch.no_grad():
        control_velocity = control.loss_fn.net(
            context["x_tau"], context["tau"], control_z
        )
        control_endpoint = flow_endpoint_from_velocity(
            context["x_tau"], context["tau"], control_velocity,
            context["x0"], float(student.conf.optimizer.sigma_min),
        )
    selective = selective_projection_and_losses(
        adapter,
        context["endpoint"], control_endpoint, context["target"], context["mask"],
        selection_mode="combined", temperature=args.spc_temperature,
        projection_mode="straight_through",
        uncertainty_gamma=args.spc_uncertainty_gamma,
        uncertainty_scale=args.spc_uncertainty_scale,
        fix_margin=args.spc_fix_margin, keep_margin=args.spc_keep_margin,
        chunk_size=args.spc_distance_chunk_size,
        boundary_shield=args.system == "full_tcfm_s2bs",
        boundary_frames=args.spc_boundary_frames,
        boundary_keep_margin=args.spc_boundary_keep_margin,
    )
    with torch.no_grad():
        target_hard = adapter.hard(context["target"])
        prefix_hard = adapter.hard(context["prefix"])
    # Descriptor quantiles are computed in FP32; cached SPC training was
    # already FP32, while full-model autocast exposes this boundary explicitly.
    generated = adapter.normalize(selective.projection.projected_btc).float()
    target = adapter.normalize(target_hard.projected_btc).float()
    prefix = adapter.normalize(prefix_hard.projected_btc).float()
    generated_pooled, generated_local = projected_descriptors(
        generated, context["mask"], prefix_last_two=prefix,
        vector_projection=projection,
        local_window_frames=args.spc_local_window_frames,
        local_max_frames=args.spc_local_max_frames,
    )
    with torch.no_grad():
        target_pooled, target_local = projected_descriptors(
            target, context["mask"], prefix_last_two=prefix,
            vector_projection=projection,
            local_window_frames=args.spc_local_window_frames,
            local_max_frames=args.spc_local_max_frames,
        )
    projected = distribution_match(
        torch.cat([generated_pooled, generated_local], -1),
        torch.cat([target_pooled, target_local], -1),
        "meanvar", center=stats["projected_center"], scale=stats["projected_scale"],
    )
    return {
        "selective_projected": projected,
        "selective_fix": selective.fix_loss,
        "selective_retention": selective.retention_loss,
        "selective_minimal": selective.minimal_loss,
        "selective_pair": selective.pair_loss,
        "boundary_retention": selective.boundary_retention_loss,
    }


def rollout_is_enabled(args):
    return args.rollout_steps > 0 or bool(args.rollout_step_choices_parsed)


def inference_aligned_losses(
    student, context, args, rollout_generator, *, steps_override=None
):
    if rollout_generator is None:
        raise RuntimeError("inference-aligned loss requires a dedicated generator")
    steps = (
        int(steps_override) if steps_override is not None else
        choose_rollout_steps(
            args.rollout_steps,
            tuple(args.rollout_step_choices_parsed),
            rollout_generator,
            context["target"].device,
        )
    )
    generated, _ = euler_rollout(
        student.loss_fn,
        context["condition"],
        steps=steps,
        generator=rollout_generator,
        temperature=args.rollout_temperature,
        cfg_scale=args.rollout_cfg_scale,
    )
    losses = rollout_temporal_losses(
        generated,
        context["target"],
        context["mask"],
        context["prefix"],
        boundary_frames=args.boundary_frames,
        curvature_weight=args.curvature_weight,
        direction_weight=args.direction_weight,
    )
    losses["rollout_steps"] = generated.new_tensor(float(steps))
    return losses


def forward_losses(
    student, teacher, waveforms, args, flow_generator,
    *, control=None, adapter=None, projection=None, stats=None,
    rollout_generator=None, rollout_steps_override=None,
):
    lengths = torch.ones(waveforms.shape[0], device=waveforms.device)
    student_outputs = student.gslm_pipeline(waveforms, lengths)
    losses, semantic_inputs, context = acoustic_losses(student, student_outputs, args, flow_generator)
    student_token_logits, tokens, token_mask = semantic_inputs
    teacher_token_logits = None
    if teacher is not None:
        with torch.no_grad():
            teacher_token_logits = teacher.gslm_pipeline(waveforms, lengths)[3]
    ce, kl = semantic_losses(
        student_token_logits,
        teacher_token_logits,
        tokens,
        token_mask,
        int(student.conf.model.extra_future_tokens),
    )
    losses["semantic_ce"] = ce
    losses["semantic_kl"] = kl
    zero = losses["cfm"].new_tensor(0.0)
    losses.update({
        "selective_projected": zero, "selective_fix": zero,
        "selective_retention": zero, "selective_minimal": zero,
        "selective_pair": zero, "boundary_retention": zero,
    })
    losses.update({
        "rollout_total": zero, "rollout_trajectory": zero,
        "rollout_boundary": zero, "rollout_motion": zero,
        "rollout_curvature": zero, "rollout_direction": zero,
        "rollout_boundary_motion": zero,
        "rollout_boundary_curvature": zero,
        "rollout_endpoint_mse": zero,
        "rollout_long_range_drift": zero,
        "rollout_steps": zero,
    })
    if args.system in {"full_tcfm_s2", "full_tcfm_s2bs"}:
        if control is None or adapter is None or projection is None or stats is None:
            raise RuntimeError("selective Family-A systems require frozen control, Mimi adapter, projection, and stats")
        with torch.no_grad():
            control_outputs = control.gslm_pipeline(waveforms, torch.ones(waveforms.shape[0], device=waveforms.device))
        losses.update(selective_losses(
            student, control, adapter, projection, stats, control_outputs, context, args
        ))
    if rollout_is_enabled(args):
        losses.update(inference_aligned_losses(
            student,
            context,
            args,
            rollout_generator,
            steps_override=rollout_steps_override,
        ))
    total = (
        losses["cfm"]
        + args.lambda_trajectory * losses["trajectory"]
        + args.lambda_boundary * losses["boundary"]
        + args.alpha_semantic * ce
        + args.delta_kl * kl
    )
    # Do not connect disabled auxiliary branches to the backward graph:
    # multiplying an undefined derivative by a numerical zero still yields
    # NaN in autograd.
    if args.lambda_selective:
        total = total + args.lambda_selective * losses["selective_projected"]
    if args.lambda_boundary_retention:
        total = total + args.lambda_boundary_retention * losses["boundary_retention"]
    if args.lambda_rollout:
        total = total + args.lambda_rollout * losses["rollout_total"]
    losses["total"] = total
    return losses


def grad_norm(parameters):
    values = [parameter.grad.detach().float().square().sum() for parameter in parameters if parameter.grad is not None]
    return float(torch.stack(values).sum().sqrt().item()) if values else 0.0


def require_finite_losses(losses, *, phase, step, microbatch=None):
    """Stop before a single non-finite loss can poison every trainable weight."""
    invalid = {
        name: float(value.detach().float().item())
        for name, value in losses.items()
        if not bool(torch.isfinite(value.detach()).all())
    }
    if invalid:
        location = f"phase={phase} step={step}"
        if microbatch is not None:
            location += f" microbatch={microbatch}"
        raise FloatingPointError(f"non-finite losses at {location}: {invalid}")


def model_trainable_state(model):
    names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    return {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
        if name in names
    }


def capture_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda"):
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    stream,
    flow_generator,
    args,
    step,
    history,
    counts,
    inference_only=False,
    rollout_generator=None,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
            "checkpoint_format": "tcfm_capacity_v1",
            "parameterization": "end_to_end",
            "step": step,
            "args": vars(args),
            "model_trainable_state": model_trainable_state(model),
            "history": history,
            "parameter_counts": counts,
            "inference_only": inference_only,
        }
    if not inference_only:
        payload.update(
            {
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "batch_stream_state": stream.state_dict(),
                "flow_generator_state": flow_generator.get_state(),
                **(
                    {"rollout_generator_state": rollout_generator.get_state()}
                    if rollout_generator is not None else {}
                ),
                "rng_state": capture_rng_state(),
            }
        )
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def evaluate(
    model, teacher, dataset, args, device, flow_generator,
    *, control=None, adapter=None, projection=None, stats=None,
    rollout_generator=None,
):
    model.eval()
    totals = {}
    count = min(args.valid_batches * args.batch_size, len(dataset))
    with torch.no_grad():
        for batch_index, start in enumerate(range(0, count, args.batch_size)):
            records = [dataset[index] for index in range(start, min(start + args.batch_size, count))]
            waveforms = torch.stack([record[1] for record in records]).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                losses = forward_losses(
                    model, teacher, waveforms, args, flow_generator,
                    control=control, adapter=adapter, projection=projection, stats=stats,
                    rollout_generator=rollout_generator,
                    rollout_steps_override=(
                        args.rollout_eval_steps if rollout_is_enabled(args) else None
                    ),
                )
            require_finite_losses(
                losses, phase="validation", step="milestone", microbatch=batch_index
            )
            for name, value in losses.items():
                totals[name] = totals.get(name, 0.0) + float(value.item())
    batches = max((count + args.batch_size - 1) // args.batch_size, 1)
    model.train()
    model.gslm_pipeline.ssl_model.eval()
    return {name: value / batches for name, value in totals.items()}


@torch.inference_mode()
def evaluate_codec(
    student_mimi, teacher_mimi, dataset, args, device, initial_codebooks
):
    student_mimi.eval()
    totals = {}
    count = min(args.codec_valid_examples, len(dataset))
    for index in range(count):
        waveform = dataset[index][1].unsqueeze(0).to(device)
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            losses = codec_reconstruction_losses(
                student_mimi, teacher_mimi, waveform, args.codec_mode,
                initial_codebooks,
            )
        require_finite_losses(
            losses, phase="codec_validation", step="milestone", microbatch=index
        )
        for name, value in losses.items():
            totals[name] = totals.get(name, 0.0) + float(value)
    return {name: value / max(count, 1) for name, value in totals.items()}


def load_adapted_control(checkpoint, base_checkpoint, config):
    control, _ = load_model(base_checkpoint, config)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload.get("model_trainable_state")
    if state is None:
        raise ValueError("matched FULL-TCFM checkpoint has no model_trainable_state")
    control.load_state_dict(state, strict=False)
    control.eval()
    for parameter in control.parameters():
        parameter.requires_grad = False
    return control, int(payload["step"])


def calibrate_selective_weights(
    student, control, adapter, projection, stats, dataset, args, device, groups,
):
    """Calibrate selective terms against CFM on the directly affected FlowHead."""
    targets = {"selective_projected": args.target_selective_grad_ratio}
    if args.system == "full_tcfm_s2bs":
        targets["boundary_retention"] = args.target_boundary_retention_grad_ratio
    if sum(targets.values()) > 0.0800001:
        raise ValueError("total selective target gradient ratio exceeds 8%")
    generator = torch.Generator(device=device).manual_seed(args.seed + 91991)
    trainable = groups["flowhead"]
    ratios = {name: [] for name in targets}
    cosines = {name: [] for name in targets}
    student.train()
    student.gslm_pipeline.ssl_model.eval()
    if args.batch_size < 2:
        raise ValueError("S2/S2BS mean/variance calibration requires batch_size >= 2")
    available_batches = len(dataset) // args.batch_size
    for index in range(min(args.calibration_batches, available_batches)):
        start = index * args.batch_size
        waveforms = torch.stack([
            dataset[item][1] for item in range(start, start + args.batch_size)
        ]).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            losses = forward_losses(
                student, None, waveforms, args, generator,
                control=control, adapter=adapter, projection=projection, stats=stats,
            )
        cfm_grad = torch.autograd.grad(losses["cfm"], trainable, retain_graph=True, allow_unused=True)
        for position, name in enumerate(targets):
            aux_grad = torch.autograd.grad(
                losses[name], trainable,
                retain_graph=position < len(targets) - 1, allow_unused=True,
            )
            cfm_sq = losses["cfm"].new_tensor(0.0)
            aux_sq = losses["cfm"].new_tensor(0.0)
            dot = losses["cfm"].new_tensor(0.0)
            for left, right in zip(aux_grad, cfm_grad):
                if left is not None:
                    aux_sq += left.float().square().sum()
                if right is not None:
                    cfm_sq += right.float().square().sum()
                if left is not None and right is not None:
                    dot += (left.float() * right.float()).sum()
            ratio = aux_sq.sqrt() / cfm_sq.sqrt().clamp_min(1e-12)
            cosine = dot / (aux_sq.sqrt() * cfm_sq.sqrt()).clamp_min(1e-12)
            if not torch.isfinite(ratio) or ratio <= 0:
                raise RuntimeError(f"invalid {name} gradient ratio: {ratio}")
            ratios[name].append(float(ratio))
            cosines[name].append(float(cosine))
    report = {"scope": "flowhead", "batches": len(next(iter(ratios.values()))), "components": {}}
    for name, target in targets.items():
        median = float(np.median(ratios[name]))
        weight = float(target / median)
        if name == "selective_projected":
            args.lambda_selective = weight
        else:
            args.lambda_boundary_retention = weight
        report["components"][name] = {
            "raw_gradient_ratios": ratios[name], "gradient_cosines": cosines[name],
            "median_unweighted_ratio": median, "target_ratio": target,
            "calibrated_weight": weight,
        }
    return report


def calibrate_rollout_weight(student, dataset, args, device, groups):
    """Match rollout-to-CFM gradient dose on the directly affected FlowHead."""
    if not 0 < args.target_rollout_grad_ratio <= 0.25:
        raise ValueError("target rollout gradient ratio must be in (0, 0.25]")
    flow_generator = torch.Generator(device=device).manual_seed(args.seed + 81101)
    rollout_generator = torch.Generator(device=device).manual_seed(args.seed + 81102)
    trainable = groups["flowhead"]
    ratios = []
    cosines = []
    student.train()
    student.gslm_pipeline.ssl_model.eval()
    available = len(dataset) // args.batch_size
    for index in range(min(args.rollout_calibration_batches, available)):
        start = index * args.batch_size
        waveforms = torch.stack([
            dataset[item][1] for item in range(start, start + args.batch_size)
        ]).to(device)
        steps_override = None
        if args.rollout_step_choices_parsed:
            steps_override = args.rollout_step_choices_parsed[
                index % len(args.rollout_step_choices_parsed)
            ]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            losses = forward_losses(
                student,
                None,
                waveforms,
                args,
                flow_generator,
                rollout_generator=rollout_generator,
                rollout_steps_override=steps_override,
            )
        cfm_grad = torch.autograd.grad(
            losses["cfm"], trainable, retain_graph=True, allow_unused=True
        )
        rollout_grad = torch.autograd.grad(
            losses["rollout_total"], trainable, allow_unused=True
        )
        cfm_sq = losses["cfm"].new_tensor(0.0)
        rollout_sq = losses["cfm"].new_tensor(0.0)
        dot = losses["cfm"].new_tensor(0.0)
        for left, right in zip(rollout_grad, cfm_grad):
            if left is not None:
                rollout_sq += left.float().square().sum()
            if right is not None:
                cfm_sq += right.float().square().sum()
            if left is not None and right is not None:
                dot += (left.float() * right.float()).sum()
        ratio = rollout_sq.sqrt() / cfm_sq.sqrt().clamp_min(1e-12)
        cosine = dot / (rollout_sq.sqrt() * cfm_sq.sqrt()).clamp_min(1e-12)
        if not torch.isfinite(ratio) or ratio <= 0:
            raise RuntimeError(f"invalid rollout gradient ratio: {ratio}")
        ratios.append(float(ratio))
        cosines.append(float(cosine))
    if not ratios:
        raise RuntimeError("no batches available for rollout gradient calibration")
    median = float(np.median(ratios))
    args.lambda_rollout = float(args.target_rollout_grad_ratio / median)
    return {
        "scope": "flowhead",
        "batches": len(ratios),
        "raw_gradient_ratios": ratios,
        "gradient_cosines": cosines,
        "median_unweighted_ratio": median,
        "target_ratio": args.target_rollout_grad_ratio,
        "calibrated_weight": args.lambda_rollout,
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--system",
        choices=["full_cfm", "full_tcfm", "full_tcfm_s2", "full_tcfm_s2bs"],
        required=True,
    )
    parser.add_argument("--train_manifest", required=True)
    parser.add_argument("--valid_manifest", required=True)
    parser.add_argument("--audio_root", required=True)
    parser.add_argument("--ckpt_path", default="checkpoints/flow_slm_1b_extended.bin")
    parser.add_argument("--conf_path", default="conf/1b_extended.yaml")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--experiment_family", default="capacity")
    parser.add_argument("--system_name", default="unnamed")
    parser.add_argument("--transformer_blocks", type=int, required=True)
    parser.add_argument(
        "--trainable_scope", choices=["partial", "full_flow_slm"], default="partial"
    )
    parser.add_argument("--train_semantic_predictor", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lambda_trajectory", type=float, default=0.1)
    parser.add_argument("--lambda_boundary", type=float, default=0.1)
    parser.add_argument("--curvature_weight", type=float, default=0.5)
    parser.add_argument("--direction_weight", type=float, default=0.1)
    parser.add_argument("--boundary_frames", type=int, default=16)
    parser.add_argument("--alpha_semantic", type=float, default=1.0)
    parser.add_argument("--delta_kl", type=float, default=0.1)
    parser.add_argument("--flowhead_lr", type=float, default=5e-5)
    parser.add_argument("--transformer_lr", type=float, default=5e-6)
    parser.add_argument("--semantic_lr", type=float, default=5e-6)
    parser.add_argument("--input_projection_lr", type=float, default=5e-6)
    parser.add_argument("--embedding_lr", type=float, default=5e-6)
    parser.add_argument("--cfg_lr", type=float, default=5e-6)
    parser.add_argument(
        "--codec_mode", choices=["decoder", "rvq", "rvq_decoder"], default=None
    )
    parser.add_argument("--codec_warmup_checkpoint", default=None)
    parser.add_argument("--lambda_codec", type=float, default=1.0)
    parser.add_argument("--codec_interface_lr", type=float, default=3e-6)
    parser.add_argument("--codec_codebook_lr", type=float, default=3e-6)
    parser.add_argument("--codec_decoder_lr", type=float, default=1e-6)
    parser.add_argument("--codec_valid_examples", type=int, default=8)
    parser.add_argument(
        "--cfg_dropout_prob", type=float, default=-1.0,
        help="negative uses conf optimizer.null_prob",
    )
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--min_lr_ratio", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation", type=int, default=8)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--eval_every", type=int, default=100)
    parser.add_argument("--valid_batches", type=int, default=8)
    parser.add_argument("--train_limit", type=int, default=0)
    parser.add_argument("--valid_limit", type=int, default=0)
    parser.add_argument("--sample_rate", type=int, default=24000)
    parser.add_argument("--prefix_sec", type=float, default=3.0)
    parser.add_argument("--future_sec", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--keep-step-checkpoints", action="store_true", default=False)
    parser.add_argument(
        "--checkpoint_steps",
        default="",
        help="comma-separated evaluation steps to retain in addition to last.pt",
    )
    parser.add_argument("--require_all_group_gradients", action="store_true")
    parser.add_argument("--matched_teacher_checkpoint", default=None)
    parser.add_argument(
        "--pc_stats_path",
        default="outputs/pctcfm/descriptor_stats/train_512.pt",
    )
    parser.add_argument("--spc_projection_dim", type=int, default=16)
    parser.add_argument("--spc_projection_seed", type=int, default=1729)
    parser.add_argument("--spc_temperature", type=float, default=0.1)
    parser.add_argument("--spc_uncertainty_gamma", type=float, default=0.05)
    parser.add_argument("--spc_uncertainty_scale", type=float, default=0.02)
    parser.add_argument("--spc_fix_margin", type=float, default=0.05)
    parser.add_argument("--spc_keep_margin", type=float, default=0.05)
    parser.add_argument("--spc_boundary_frames", type=int, default=16)
    parser.add_argument("--spc_boundary_keep_margin", type=float, default=0.05)
    parser.add_argument("--spc_distance_chunk_size", type=int, default=2048)
    parser.add_argument("--spc_local_window_frames", type=int, default=6)
    parser.add_argument("--spc_local_max_frames", type=int, default=62)
    parser.add_argument("--target_selective_grad_ratio", type=float, default=0.05)
    parser.add_argument("--target_boundary_retention_grad_ratio", type=float, default=0.01)
    parser.add_argument("--lambda_selective", type=float, default=0.0)
    parser.add_argument("--lambda_boundary_retention", type=float, default=0.0)
    parser.add_argument("--calibration_batches", type=int, default=3)
    parser.add_argument("--rollout_steps", type=int, default=0)
    parser.add_argument(
        "--rollout_step_choices", default="",
        help="comma-separated random Euler step counts, e.g. 2,4,8",
    )
    parser.add_argument("--rollout_eval_steps", type=int, default=32)
    parser.add_argument("--rollout_temperature", type=float, default=0.8)
    parser.add_argument("--rollout_cfg_scale", type=float, default=0.3)
    parser.add_argument("--lambda_rollout", type=float, default=0.0)
    parser.add_argument(
        "--fixed_rollout_lambda",
        type=float,
        default=None,
        help="use this fixed rollout coefficient and skip per-run gradient calibration",
    )
    parser.add_argument("--target_rollout_grad_ratio", type=float, default=0.10)
    parser.add_argument("--rollout_calibration_batches", type=int, default=3)
    parser.add_argument(
        "--rollout_flowhead_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--detect_anomaly_after",
        type=int,
        default=0,
        help="enable autograd anomaly detection at and after this step; 0 disables it",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.rollout_step_choices_parsed = list(
        parse_step_choices(args.rollout_step_choices)
    )
    args.checkpoint_steps_parsed = list(parse_step_choices(args.checkpoint_steps))
    selective_system = args.system in {"full_tcfm_s2", "full_tcfm_s2bs"}
    if args.trainable_scope != "full_flow_slm" or args.transformer_blocks != 28:
        raise ValueError("confirmatory Family-A FULL systems require full_flow_slm and 28 blocks")
    if args.system == "full_cfm" and (args.lambda_trajectory != 0 or args.lambda_boundary != 0):
        raise ValueError("FULL-CFM must not include TCFM weights")
    if args.system != "full_cfm" and (args.lambda_trajectory <= 0 or args.lambda_boundary <= 0):
        raise ValueError("TCFM-family systems require positive trajectory and boundary weights")
    if selective_system and not args.matched_teacher_checkpoint:
        raise ValueError("S2/S2BS require --matched_teacher_checkpoint")
    if selective_system and args.delta_kl > 0:
        raise ValueError("selective systems avoid a third full-model copy; use semantic CE guardrail")
    if bool(args.codec_mode) != bool(args.codec_warmup_checkpoint):
        raise ValueError("codec_mode and codec_warmup_checkpoint must be supplied together")
    if args.codec_mode and args.lambda_codec <= 0:
        raise ValueError("joint codec adaptation requires positive lambda_codec")
    if args.rollout_steps < 0:
        raise ValueError("rollout_steps must be nonnegative")
    if args.rollout_steps and args.rollout_step_choices_parsed:
        raise ValueError("use rollout_steps or rollout_step_choices, not both")
    if rollout_is_enabled(args) and args.rollout_eval_steps <= 0:
        raise ValueError("rollout evaluation steps must be positive")
    if not rollout_is_enabled(args) and args.lambda_rollout != 0:
        raise ValueError("lambda_rollout requires an enabled rollout")
    if args.fixed_rollout_lambda is not None:
        if not rollout_is_enabled(args):
            raise ValueError("fixed_rollout_lambda requires an enabled rollout")
        if args.fixed_rollout_lambda <= 0:
            raise ValueError("fixed_rollout_lambda must be positive")
        if args.lambda_rollout not in (0.0, args.fixed_rollout_lambda):
            raise ValueError("lambda_rollout conflicts with fixed_rollout_lambda")
        args.lambda_rollout = float(args.fixed_rollout_lambda)
    invalid_checkpoint_steps = {
        value for value in args.checkpoint_steps_parsed
        if value <= 0 or value > args.steps or value % args.eval_every != 0
    }
    if invalid_checkpoint_steps:
        raise ValueError(
            "checkpoint_steps must be positive evaluation milestones no larger than steps: "
            f"{sorted(invalid_checkpoint_steps)}"
        )
    if args.delta_kl > 0 and not args.train_semantic_predictor:
        print("KL still regularizes Transformer states while semantic predictor remains frozen", flush=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("end-to-end capacity training requires a Slurm GPU allocation")

    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    student, conf = load_model(args.ckpt_path, args.conf_path)
    if args.cfg_dropout_prob < 0:
        args.cfg_dropout_prob = float(getattr(conf.optimizer, "null_prob", 0.0))
    if not 0 <= args.cfg_dropout_prob <= 1:
        raise ValueError("cfg_dropout_prob must be in [0,1]")
    teacher = None
    if args.delta_kl > 0:
        teacher = copy.deepcopy(student).eval()
        for parameter in teacher.parameters():
            parameter.requires_grad = False

    codec_teacher = None
    codec_initial_codebooks = None
    codec_warmup_step = None
    if args.codec_mode:
        codec_teacher = copy.deepcopy(
            student.gslm_pipeline.ssl_model.model
        ).eval()
        for parameter in codec_teacher.parameters():
            parameter.requires_grad = False

    groups = configure_trainable_modules(
        student,
        args.transformer_blocks,
        args.train_semantic_predictor,
        args.trainable_scope,
    )
    if args.codec_mode:
        codec_groups, codec_initial_codebooks, codec_warmup_step = load_codec_warmup(
            student, args.codec_mode, args.codec_warmup_checkpoint
        )
        for name, parameters in codec_groups.items():
            groups[f"codec_{name}"] = parameters
    student.gslm_pipeline.decoder.gradient_checkpointing = args.gradient_checkpointing
    student.loss_fn.net.grad_checkpointing = (
        args.rollout_flowhead_checkpointing and rollout_is_enabled(args)
    )
    student = student.to(device)
    if teacher is not None:
        teacher.gslm_pipeline.decoder.gradient_checkpointing = False
        teacher = teacher.to(device)
    if codec_teacher is not None:
        codec_teacher = codec_teacher.to(device).eval()
        codec_initial_codebooks = [
            value.to(device) for value in codec_initial_codebooks
        ]
    control = None
    control_step = None
    adapter = None
    projection = None
    descriptor_stats = None
    if selective_system:
        control, control_step = load_adapted_control(
            args.matched_teacher_checkpoint, args.ckpt_path, args.conf_path
        )
        control.gslm_pipeline.decoder.gradient_checkpointing = False
        control = control.to(device).eval()
        # In joint CA-TCFM the selective objective must use a fixed codec
        # reference.  Sharing the trainable student Mimi lets adapter calls
        # interfere with optimizer group identity and makes the success
        # geometry move during training.  Snapshot after warm-up instead.
        adapter_mimi = (
            copy.deepcopy(student.gslm_pipeline.ssl_model.model).eval()
            if args.codec_mode else student.gslm_pipeline.ssl_model.model
        )
        adapter = MimiRVQAdapter(
            adapter_mimi,
            torch.from_numpy(np.load(REPO_ROOT / "statistics/mimi_mean.npy")).float(),
            torch.from_numpy(np.load(REPO_ROOT / "statistics/mimi_std.npy")).float(),
            num_quantizers=16,
        ).to(device)
        projection = deterministic_projection(
            512, args.spc_projection_dim, args.spc_projection_seed, device=device
        )
        raw_stats = torch.load(args.pc_stats_path, map_location="cpu", weights_only=False)
        if int(raw_stats.get("num_quantizers", -1)) != 16:
            raise ValueError("descriptor stats must use 16 codebooks")
        if int(raw_stats.get("projection_seed", -1)) != args.spc_projection_seed:
            raise ValueError("descriptor stats projection seed mismatch")
        descriptor_stats = {
            "projected_center": raw_stats["projected_center"].to(device),
            "projected_scale": raw_stats["projected_scale"].to(device),
        }
    counts = parameter_counts(student, groups)

    optimizer_groups = [
        {"params": groups["flowhead"], "lr": args.flowhead_lr, "name": "flowhead"},
    ]
    if groups["transformer"]:
        optimizer_groups.append(
            {"params": groups["transformer"], "lr": args.transformer_lr, "name": "transformer"}
        )
    if groups["semantic_predictor"]:
        optimizer_groups.append(
            {"params": groups["semantic_predictor"], "lr": args.semantic_lr, "name": "semantic_predictor"}
        )
    extra_group_lrs = {
        "continuous_input_projection": args.input_projection_lr,
        "semantic_embeddings": args.embedding_lr,
        "cfg_embedding": args.cfg_lr,
    }
    for name, learning_rate in extra_group_lrs.items():
        if groups.get(name):
            optimizer_groups.append(
                {"params": groups[name], "lr": learning_rate, "name": name}
            )
    for name, parameters in groups.items():
        if not name.startswith("codec_"):
            continue
        bare_name = name.removeprefix("codec_")
        learning_rate = (
            args.codec_codebook_lr if bare_name == "acoustic_codebooks" else
            args.codec_decoder_lr if bare_name.startswith("decoder_") else
            args.codec_interface_lr
        )
        optimizer_groups.append(
            {"params": parameters, "lr": learning_rate, "name": name}
        )
    optimizer = torch.optim.AdamW(
        optimizer_groups,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    if args.warmup_steps < 0 or args.warmup_steps >= args.steps:
        raise ValueError("warmup_steps must be nonnegative and less than total steps")
    if not 0 < args.min_lr_ratio <= 1:
        raise ValueError("min_lr_ratio must be in (0,1]")

    def lr_factor(current_step):
        if args.warmup_steps and current_step < args.warmup_steps:
            return max((current_step + 1) / args.warmup_steps, 1e-8)
        progress = (current_step - args.warmup_steps) / max(
            args.steps - args.warmup_steps, 1
        )
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    duration = args.prefix_sec + args.future_sec
    train_data = ManifestAudioDataset(
        args.train_manifest,
        args.audio_root,
        args.sample_rate,
        duration,
        args.train_limit or None,
    )
    valid_data = ManifestAudioDataset(
        args.valid_manifest,
        args.audio_root,
        args.sample_rate,
        duration,
        args.valid_limit or None,
    )
    stream = MatchedAudioBatchStream(train_data, args.batch_size, args.seed + 100)
    flow_generator = torch.Generator(device=device)
    flow_generator.manual_seed(args.seed + 200)
    rollout_generator = torch.Generator(device=device)
    rollout_generator.manual_seed(args.seed + 300)
    history = []
    step = 0
    calibration = None
    rollout_calibration = None
    if args.resume:
        payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        if payload.get("inference_only", False):
            raise ValueError("resume requires last.pt; best_valid_total.pt is inference-only")
        student.load_state_dict(payload["model_trainable_state"], strict=False)
        optimizer.load_state_dict(payload["optimizer_state"])
        if "scheduler_state" not in payload:
            raise ValueError("resume checkpoint predates scheduler-state support")
        scheduler.load_state_dict(payload["scheduler_state"])
        stream.load_state_dict(payload["batch_stream_state"])
        flow_generator.set_state(payload["flow_generator_state"])
        if rollout_is_enabled(args):
            if "rollout_generator_state" not in payload:
                raise ValueError("resume checkpoint predates rollout-generator support")
            rollout_generator.set_state(payload["rollout_generator_state"])
        restore_rng_state(payload["rng_state"])
        history = list(payload.get("history", []))
        step = int(payload["step"])
        saved_args = payload.get("args", {})
        args.lambda_selective = float(saved_args.get("lambda_selective", args.lambda_selective))
        args.lambda_boundary_retention = float(
            saved_args.get("lambda_boundary_retention", args.lambda_boundary_retention)
        )
        args.lambda_rollout = float(
            saved_args.get("lambda_rollout", args.lambda_rollout)
        )
        calibration_path = output_dir / "gradient_calibration.json"
        if calibration_path.is_file():
            calibration = json.loads(calibration_path.read_text())
        rollout_calibration_path = output_dir / "rollout_gradient_calibration.json"
        if rollout_calibration_path.is_file():
            rollout_calibration = json.loads(rollout_calibration_path.read_text())
    else:
        if selective_system:
            calibration = calibrate_selective_weights(
                student, control, adapter, projection, descriptor_stats,
                train_data, args, device, groups,
            )
            save_json(output_dir / "gradient_calibration.json", calibration)
        if rollout_is_enabled(args) and args.fixed_rollout_lambda is None:
            rollout_calibration = calibrate_rollout_weight(
                student, train_data, args, device, groups
            )
            save_json(
                output_dir / "rollout_gradient_calibration.json",
                rollout_calibration,
            )
        elif rollout_is_enabled(args):
            rollout_calibration = {
                "mode": "fixed_shared_coefficient",
                "lambda_rollout": args.lambda_rollout,
                "calibration_batches": 0,
                "target_rollout_grad_ratio": None,
            }
            save_json(
                output_dir / "rollout_gradient_calibration.json",
                rollout_calibration,
            )

    metadata = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "args": vars(args),
        "base_checkpoint": str(Path(args.ckpt_path).resolve()),
        "base_checkpoint_sha256": os.environ.get("CATCFM_BASE_SHA256")
        or sha256_file(args.ckpt_path),
        "base_config": str(Path(args.conf_path).resolve()),
        "manifests": {
            "train": str(Path(args.train_manifest).resolve()),
            "train_sha256": sha256_file(args.train_manifest),
            "valid": str(Path(args.valid_manifest).resolve()),
            "valid_sha256": sha256_file(args.valid_manifest),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "version_control": {"git": "unavailable", "dirty_tree": "unavailable"},
        "architecture": {
            "transformer_layers_total": len(student.gslm_pipeline.decoder.decoder.layers),
            "transformer_layers_trainable": args.transformer_blocks,
            "trainable_scope": args.trainable_scope,
            "mimi_frozen": all(
                not parameter.requires_grad for parameter in student.gslm_pipeline.ssl_model.parameters()
            ),
            "codec_mode": args.codec_mode,
            "codec_warmup_checkpoint": args.codec_warmup_checkpoint,
            "codec_warmup_step": codec_warmup_step,
            "selective_codec_reference": (
                "warmup_frozen_snapshot" if selective_system and args.codec_mode
                else "student_frozen_codec" if selective_system else None
            ),
            "waveform_encoder_frozen": all(
                not parameter.requires_grad
                for parameter in student.gslm_pipeline.ssl_model.model.encoder.parameters()
            ),
        },
        "family_a": {
            "system": args.system,
            "matched_teacher_checkpoint": args.matched_teacher_checkpoint,
            "matched_teacher_step": control_step,
            "selective_gradient_calibration": calibration,
            "mimi_codebooks": 16 if selective_system else None,
        },
        "ia_tcfm": {
            "enabled": rollout_is_enabled(args),
            "solver": "euler",
            "training_steps": (
                args.rollout_steps or args.rollout_step_choices_parsed
            ),
            "evaluation_steps": args.rollout_eval_steps,
            "temperature": args.rollout_temperature,
            "cfg_scale": args.rollout_cfg_scale,
            "gradient_calibration": rollout_calibration,
            "conditioning": "oracle-semantic teacher-forced causal context",
            "mimi_frozen": True,
        },
        "parameter_counts": counts,
        "dataset": {"train": len(train_data), "valid": len(valid_data)},
        "slurm": {
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "node": os.environ.get("SLURMD_NODENAME"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
    }
    save_json(output_dir / "training_metadata.json", metadata)
    with open(output_dir / "config.yaml", "w") as handle:
        yaml.safe_dump(vars(args), handle, sort_keys=True)
    print(json.dumps(counts, indent=2), flush=True)

    best_valid = min(
        (row["valid_total"] for row in history if "valid_total" in row),
        default=float("inf"),
    )
    optimizer.zero_grad(set_to_none=True)
    while step < args.steps:
        step += 1
        student.train()
        # Parent ``train()`` toggles every child. Mimi is a frozen feature
        # extractor and must stay in inference mode for deterministic targets.
        student.gslm_pipeline.ssl_model.eval()
        accumulated = {}
        for microbatch in range(args.gradient_accumulation):
            _, waveforms = stream.next()
            waveforms = waveforms.to(device, non_blocking=True)
            anomaly_context = (
                torch.autograd.detect_anomaly(check_nan=True)
                if args.detect_anomaly_after and step >= args.detect_anomaly_after
                else contextlib.nullcontext()
            )
            with anomaly_context:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    losses = forward_losses(
                        student, teacher, waveforms, args, flow_generator,
                        control=control, adapter=adapter, projection=projection,
                        stats=descriptor_stats,
                        rollout_generator=rollout_generator,
                    )
                    if args.codec_mode:
                        flow_total = losses["total"]
                        codec_losses = codec_reconstruction_losses(
                            student.gslm_pipeline.ssl_model.model,
                            codec_teacher,
                            waveforms,
                            args.codec_mode,
                            codec_initial_codebooks,
                        )
                        losses["flow_total"] = flow_total
                        losses.update({
                            f"codec_{name}": value
                            for name, value in codec_losses.items()
                        })
                        losses["total"] = (
                            flow_total + args.lambda_codec * codec_losses["total"]
                        )
                    scaled_total = losses["total"] / args.gradient_accumulation
                require_finite_losses(
                    losses, phase="training", step=step, microbatch=microbatch
                )
                scaled_total.backward()
            for name, value in losses.items():
                accumulated[name] = accumulated.get(name, 0.0) + float(value.detach().item()) / args.gradient_accumulation

        norms = {f"grad_norm_{name}": grad_norm(parameters) for name, parameters in groups.items()}
        invalid = {name: value for name, value in norms.items() if not math.isfinite(value)}
        if invalid:
            raise FloatingPointError(
                f"non-finite module-group gradients at step={step}: {invalid}"
            )
        if args.require_all_group_gradients and step == 1:
            invalid = {name: value for name, value in norms.items() if value <= 0}
            if invalid:
                raise RuntimeError(f"missing or invalid required module-group gradient: {invalid}")
        total_grad_norm = torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in student.parameters() if parameter.requires_grad],
            args.grad_clip,
            error_if_nonfinite=True,
        )
        if not bool(torch.isfinite(total_grad_norm)):
            raise FloatingPointError(
                f"non-finite global gradient norm at step={step}: {total_grad_norm}"
            )
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        if step % args.eval_every == 0 or step == args.steps:
            valid_generator = torch.Generator(device=device)
            # Checkpoint selection must compare milestones on the same flow
            # path. The external hard evaluator is also fixed/matched.
            valid_generator.manual_seed(args.seed + 100000)
            valid_rollout_generator = torch.Generator(device=device)
            valid_rollout_generator.manual_seed(args.seed + 100001)
            valid = evaluate(
                student, teacher, valid_data, args, device, valid_generator,
                control=control, adapter=adapter, projection=projection,
                stats=descriptor_stats,
                rollout_generator=valid_rollout_generator,
            )
            if args.codec_mode:
                codec_valid = evaluate_codec(
                    student.gslm_pipeline.ssl_model.model,
                    codec_teacher,
                    valid_data,
                    args,
                    device,
                    codec_initial_codebooks,
                )
                valid["flow_total"] = valid["total"]
                valid.update({
                    f"codec_{name}": value
                    for name, value in codec_valid.items()
                })
                valid["total"] = (
                    valid["flow_total"]
                    + args.lambda_codec * codec_valid["total"]
                )
            row = {
                "step": step,
                **{f"train_{name}": value for name, value in accumulated.items()},
                **{f"valid_{name}": value for name, value in valid.items()},
                **norms,
                **{f"lr_{group['name']}": group["lr"] for group in optimizer.param_groups},
            }
            history.append(row)
            save_json(output_dir / "history.json", history)
            print(json.dumps(row, sort_keys=True), flush=True)
            if args.keep_step_checkpoints or step in args.checkpoint_steps_parsed:
                save_checkpoint(
                    checkpoint_dir / f"step_{step:06d}.pt",
                    student,
                    optimizer,
                    scheduler,
                    stream,
                    flow_generator,
                    args,
                    step,
                    history,
                    counts,
                    rollout_generator=rollout_generator,
                )
            save_checkpoint(
                checkpoint_dir / "last.pt",
                student,
                optimizer,
                scheduler,
                stream,
                flow_generator,
                args,
                step,
                history,
                counts,
                rollout_generator=rollout_generator,
            )
            if valid["total"] < best_valid:
                best_valid = valid["total"]
                save_checkpoint(
                    checkpoint_dir / "best_valid_total.pt",
                    student,
                    optimizer,
                    scheduler,
                    stream,
                    flow_generator,
                    args,
                    step,
                    history,
                    counts,
                    inference_only=True,
                    rollout_generator=rollout_generator,
                )


if __name__ == "__main__":
    main()
