import json
import math
import random
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sequence_mask(lengths, max_len, device=None):
    device = device or lengths.device
    return torch.arange(max_len, device=device).unsqueeze(0) < lengths.to(device).unsqueeze(1)


class TCFMDumpDataset(Dataset):
    def __init__(self, path):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.records = payload["records"]
        self.meta = payload.get("meta", {})

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.records[index]


def _pad_frames(value, max_len):
    if value.shape[0] == max_len:
        return value
    if value.ndim == 1:
        return F.pad(value, (0, max_len - value.shape[0]))
    return F.pad(value, (0, 0, 0, max_len - value.shape[0]))


def tcfm_collate(records):
    max_len = max(int(record["length"]) for record in records)
    batch = {"utt_id": [record["utt_id"] for record in records]}
    for key in ("x1", "x0", "tau", "x_tau", "z_t", "u_gt"):
        batch[key] = torch.stack([_pad_frames(record[key], max_len) for record in records])
    batch["prefix_last_two"] = torch.stack([record["prefix_last_two"] for record in records])
    lengths = torch.tensor([int(record["length"]) for record in records], dtype=torch.long)
    batch["lengths"] = lengths
    batch["mask"] = sequence_mask(lengths, max_len)
    for key in ("q0_target", "q0_pred", "q0_confidence", "q0_entropy", "q0_correct", "token_mask"):
        if all(key in record for record in records):
            batch[key] = torch.stack([_pad_frames(record[key], max_len) for record in records])
    return batch


def masked_mean(value, mask, eps=1e-8):
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    mask = mask.to(dtype=value.dtype, device=value.device)
    return (value * mask).sum() / mask.sum().clamp_min(eps)


def masked_mse(a, b, mask):
    return masked_mean((a - b).square(), mask)


def flow_endpoint_from_velocity(x_tau, tau, velocity, x0, sigma_min):
    return x_tau + (1.0 - tau.unsqueeze(-1)) * velocity - sigma_min * x0


def sample_flow_path(x1, sigma_min, t_dist, generator):
    x0 = torch.randn(x1.shape, device=x1.device, dtype=x1.dtype, generator=generator)
    shape = x1.shape[:2]
    if t_dist == "uniform":
        tau = torch.rand(shape, device=x1.device, dtype=x1.dtype, generator=generator)
    elif t_dist == "logit_normal":
        tau = torch.sigmoid(
            torch.randn(shape, device=x1.device, dtype=x1.dtype, generator=generator)
        )
    else:
        raise ValueError(f"unsupported flow-time distribution: {t_dist}")
    x_tau = (1.0 - (1.0 - sigma_min) * tau.unsqueeze(-1)) * x0
    x_tau = x_tau + tau.unsqueeze(-1) * x1
    target_velocity = x1 - (1.0 - sigma_min) * x0
    return x0, tau, x_tau, target_velocity


def tensor_fingerprint(*values):
    digest = hashlib.sha256()
    for value in values:
        tensor = value.detach().float().cpu().contiguous()
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


class MatchedBatchStream:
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
        return tcfm_collate([self.dataset[index] for index in indices])

    def state_dict(self):
        return {
            "generator_state": self.generator.get_state(),
            "order": self.order.clone(),
            "position": self.position,
            "batch_size": self.batch_size,
        }

    def load_state_dict(self, state):
        if int(state["batch_size"]) != self.batch_size:
            raise ValueError("resume batch size does not match checkpoint")
        self.generator.set_state(state["generator_state"])
        self.order = state["order"].clone()
        self.position = int(state["position"])


class LoRALinear(nn.Module):
    def __init__(self, base_linear, rank=4, alpha=8, dropout=0.05):
        super().__init__()
        self.base_linear = base_linear
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)
        for parameter in self.base_linear.parameters():
            parameter.requires_grad = False
        kwargs = {"device": base_linear.weight.device, "dtype": base_linear.weight.dtype, "bias": False}
        self.lora_a = nn.Linear(base_linear.in_features, rank, **kwargs)
        self.lora_b = nn.Linear(rank, base_linear.out_features, **kwargs)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, value):
        return self.base_linear(value) + self.scale * self.lora_b(self.lora_a(self.dropout(value)))


def inject_lora(module, rank=4, alpha=8, dropout=0.05):
    replaced = []
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
            replaced.append(name)
            continue
        for sub_name in inject_lora(child, rank=rank, alpha=alpha, dropout=dropout):
            replaced.append(f"{name}.{sub_name}")
    return replaced


def lora_state_dict(module):
    return {key: value.detach().cpu() for key, value in module.state_dict().items() if "lora_" in key}


def trainable_state_dict(module):
    """Return only tensors that belong to trainable parameters.

    The names are taken from ``named_parameters`` rather than inferred from a
    particular adapter implementation, so the same checkpoint contract works
    for LoRA and complete FlowHead fine-tuning.
    """
    trainable_names = {name for name, parameter in module.named_parameters() if parameter.requires_grad}
    return {
        name: value.detach().cpu()
        for name, value in module.state_dict().items()
        if name in trainable_names
    }


def configure_flowhead_trainable(flowhead, parameterization, *, rank=4, alpha=8, dropout=0.05):
    """Configure an isolated FlowHead for adapter or full-module training."""
    if parameterization == "adapter":
        replaced = inject_lora(flowhead, rank=rank, alpha=alpha, dropout=dropout)
        for name, parameter in flowhead.named_parameters():
            parameter.requires_grad = "lora_" in name
        return replaced
    if parameterization == "full":
        for parameter in flowhead.parameters():
            parameter.requires_grad = True
        return []
    raise ValueError(f"unsupported FlowHead parameterization: {parameterization}")


def load_flowhead_adaptation(flowhead, payload):
    """Load a legacy LoRA or redesigned full-FlowHead checkpoint payload."""
    parameterization = payload.get("parameterization")
    if parameterization is None:
        parameterization = payload.get("args", {}).get("parameterization", "adapter")
    if parameterization == "adapter":
        config = payload.get("args", {})
        replaced = configure_flowhead_trainable(
            flowhead,
            "adapter",
            rank=int(config.get("lora_rank", 4)),
            alpha=int(config.get("lora_alpha", 8)),
            dropout=float(config.get("lora_dropout", 0.05)),
        )
        state = payload.get("trainable_state", payload.get("lora_state"))
    elif parameterization == "full":
        replaced = configure_flowhead_trainable(flowhead, "full")
        state = payload.get("flowhead_state", payload.get("trainable_state"))
    else:
        raise ValueError(f"unsupported checkpoint parameterization: {parameterization}")
    if state is None:
        raise KeyError("checkpoint has no FlowHead adaptation state")
    missing, unexpected = flowhead.load_state_dict(state, strict=False)
    return {
        "parameterization": parameterization,
        "replaced": replaced,
        "missing": missing,
        "unexpected": unexpected,
    }


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
