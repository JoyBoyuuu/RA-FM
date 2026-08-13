"""End-to-end TCFM capacity trainer for partial Transformer unfreezing.

Unlike the cached FlowHead trainer, this entry point starts from waveform
batches so gradients from acoustic endpoint losses can reach selected OpenELM
blocks. Mimi remains frozen and a separate frozen base model can provide the
semantic KL teacher.
"""

import argparse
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
    return {
        "cfm": cfm,
        "trajectory": trajectory["transition"],
        "boundary": trajectory["boundary"],
        "endpoint_mse": masked_mse(endpoint, future_clean, future_mask),
        **trajectory,
    }, (token_logits, tokens, token_mask)


def forward_losses(student, teacher, waveforms, args, flow_generator):
    lengths = torch.ones(waveforms.shape[0], device=waveforms.device)
    student_outputs = student.gslm_pipeline(waveforms, lengths)
    losses, semantic_inputs = acoustic_losses(student, student_outputs, args, flow_generator)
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
    losses["total"] = (
        losses["cfm"]
        + args.lambda_trajectory * losses["trajectory"]
        + args.lambda_boundary * losses["boundary"]
        + args.alpha_semantic * ce
        + args.delta_kl * kl
    )
    return losses


def grad_norm(parameters):
    values = [parameter.grad.detach().float().square().sum() for parameter in parameters if parameter.grad is not None]
    return float(torch.stack(values).sum().sqrt().item()) if values else 0.0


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


def evaluate(model, teacher, dataset, args, device, flow_generator):
    model.eval()
    totals = {}
    count = min(args.valid_batches * args.batch_size, len(dataset))
    with torch.no_grad():
        for start in range(0, count, args.batch_size):
            records = [dataset[index] for index in range(start, min(start + args.batch_size, count))]
            waveforms = torch.stack([record[1] for record in records]).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                losses = forward_losses(model, teacher, waveforms, args, flow_generator)
            for name, value in losses.items():
                totals[name] = totals.get(name, 0.0) + float(value.item())
    batches = max((count + args.batch_size - 1) // args.batch_size, 1)
    model.train()
    model.gslm_pipeline.ssl_model.eval()
    return {name: value / batches for name, value in totals.items()}


def parse_args():
    parser = argparse.ArgumentParser()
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
    parser.add_argument("--require_all_group_gradients", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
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

    groups = configure_trainable_modules(
        student,
        args.transformer_blocks,
        args.train_semantic_predictor,
        args.trainable_scope,
    )
    student.gslm_pipeline.decoder.gradient_checkpointing = args.gradient_checkpointing
    student = student.to(device)
    if teacher is not None:
        teacher.gslm_pipeline.decoder.gradient_checkpointing = False
        teacher = teacher.to(device)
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
    history = []
    step = 0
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
        restore_rng_state(payload["rng_state"])
        history = list(payload.get("history", []))
        step = int(payload["step"])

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
        for _ in range(args.gradient_accumulation):
            _, waveforms = stream.next()
            waveforms = waveforms.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                losses = forward_losses(student, teacher, waveforms, args, flow_generator)
                scaled_total = losses["total"] / args.gradient_accumulation
            scaled_total.backward()
            for name, value in losses.items():
                accumulated[name] = accumulated.get(name, 0.0) + float(value.detach().item()) / args.gradient_accumulation

        norms = {f"grad_norm_{name}": grad_norm(parameters) for name, parameters in groups.items()}
        if args.require_all_group_gradients and step == 1:
            invalid = {
                name: value
                for name, value in norms.items()
                if not math.isfinite(value) or value <= 0
            }
            if invalid:
                raise RuntimeError(f"missing or invalid required module-group gradient: {invalid}")
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in student.parameters() if parameter.requires_grad], args.grad_clip
        )
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        if step % args.eval_every == 0 or step == args.steps:
            valid_generator = torch.Generator(device=device)
            valid_generator.manual_seed(args.seed + 100000 + step)
            valid = evaluate(student, teacher, valid_data, args, device, valid_generator)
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
            if args.keep_step_checkpoints:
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
                )


if __name__ == "__main__":
    main()
