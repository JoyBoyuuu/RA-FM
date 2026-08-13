"""Exact, soft, and straight-through adapters for Mimi's split residual VQ."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn


@dataclass
class ProjectionResult:
    projected_btc: torch.Tensor
    codes_btk: torch.Tensor | None = None
    probabilities: tuple[torch.Tensor, ...] = ()


class _HardForwardSoftBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hard: torch.Tensor, soft: torch.Tensor) -> torch.Tensor:
        return hard

    @staticmethod
    def backward(ctx, gradient: torch.Tensor):
        return None, gradient


def resolve_temperatures(
    temperature: float | Sequence[float] | torch.Tensor,
    count: int,
    *,
    device: torch.device,
    minimum: float = 1e-4,
) -> torch.Tensor:
    values = torch.as_tensor(temperature, device=device, dtype=torch.float32).flatten()
    if values.numel() == 1:
        values = values.repeat(count)
    if values.numel() != count:
        raise ValueError(f"expected one or {count} temperatures, got {values.numel()}")
    if not torch.isfinite(values).all() or (values <= 0).any():
        raise ValueError("temperatures must be finite and positive")
    return values.clamp_min(minimum)


def annealed_temperature(start: float, end: float, step: int, total_steps: int, mode: str = "cosine") -> float:
    if start <= 0 or end <= 0 or total_steps < 1:
        raise ValueError("temperatures and total_steps must be positive")
    fraction = min(max(step / total_steps, 0.0), 1.0)
    if mode == "linear":
        weight = fraction
    elif mode == "cosine":
        weight = 0.5 - 0.5 * torch.cos(torch.tensor(fraction * torch.pi)).item()
    elif mode == "exponential":
        return float(start * (end / start) ** fraction)
    else:
        raise ValueError(f"unsupported annealing mode: {mode}")
    return float(start + weight * (end - start))


def calibrate_temperature_to_entropy(
    distance_sq: torch.Tensor,
    target_entropy: float,
    *,
    minimum: float = 0.001,
    maximum: float = 10.0,
    iterations: int = 32,
) -> float:
    """Binary-search a temperature whose mean categorical entropy matches a target."""
    if distance_sq.ndim != 2 or distance_sq.shape[1] < 2:
        raise ValueError("distance_sq must be [N,C] with at least two codes")
    max_entropy = float(torch.log(torch.tensor(distance_sq.shape[1], dtype=torch.float64)))
    if not 0 <= target_entropy <= max_entropy:
        raise ValueError(f"target entropy must be in [0,{max_entropy}]")
    low, high = float(minimum), float(maximum)
    detached = distance_sq.detach().float()
    for _ in range(iterations):
        middle = (low + high) / 2
        probabilities = torch.softmax(-detached / middle, dim=-1)
        entropy = float((-(probabilities * probabilities.clamp_min(1e-30).log()).sum(-1)).mean())
        if entropy < target_entropy:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def _soft_code(
    residual_bct: torch.Tensor,
    codebook: torch.Tensor,
    temperature: torch.Tensor,
    *,
    chunk_size: int,
    return_probabilities: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    batch, channels, frames = residual_bct.shape
    flattened = residual_bct.transpose(1, 2).reshape(-1, channels).float()
    codebook = codebook.detach().to(device=flattened.device, dtype=torch.float32)
    quantized_chunks = []
    probability_chunks = []
    for start in range(0, flattened.shape[0], chunk_size):
        values = flattened[start : start + chunk_size]
        distances = (
            values.square().sum(1, keepdim=True)
            + codebook.square().sum(1).unsqueeze(0)
            - 2.0 * values @ codebook.T
        ).clamp_min(0.0)
        probabilities = torch.softmax(-distances / temperature, dim=-1)
        quantized_chunks.append(probabilities @ codebook)
        if return_probabilities:
            probability_chunks.append(probabilities)
    quantized = torch.cat(quantized_chunks).view(batch, frames, channels).transpose(1, 2)
    probability = (
        torch.cat(probability_chunks).view(batch, frames, codebook.shape[0])
        if return_probabilities else None
    )
    return quantized, probability


def _detached_module_call(module: nn.Module, value: torch.Tensor) -> torch.Tensor:
    """Apply a codec projection while differentiating only with respect to input."""
    parameters = {
        name: parameter.detach() for name, parameter in module.named_parameters()
    }
    buffers = {name: buffer.detach() for name, buffer in module.named_buffers()}
    return torch.func.functional_call(module, (parameters, buffers), (value,))


def _soft_branch(
    rvq,
    raw_bct: torch.Tensor,
    layers: int,
    temperatures: torch.Tensor,
    offset: int,
    *,
    chunk_size: int,
    return_probabilities: bool,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    residual = (
        _detached_module_call(rvq.input_proj, raw_bct)
        if rvq.input_proj is not None else raw_bct
    )
    residual = residual.float()
    quantized_sum = torch.zeros_like(residual)
    probabilities = []
    for local_index, layer in enumerate(rvq.layers[:layers]):
        quantized, assignment = _soft_code(
            residual,
            layer.codebook.embed,
            temperatures[offset + local_index],
            chunk_size=chunk_size,
            return_probabilities=return_probabilities,
        )
        quantized_sum = quantized_sum + quantized
        residual = residual - quantized
        if assignment is not None:
            probabilities.append(assignment)
    if rvq.output_proj is not None:
        quantized_sum = _detached_module_call(rvq.output_proj, quantized_sum)
    return quantized_sum, probabilities


class MimiRVQAdapter(nn.Module):
    """Frozen Mimi RVQ with the exact Flow-normalization boundary."""

    def __init__(
        self,
        mimi,
        mean: torch.Tensor,
        std: torch.Tensor,
        num_quantizers: int = 16,
        *,
        freeze_mimi: bool = True,
    ):
        super().__init__()
        self.mimi = mimi
        self.num_quantizers = int(num_quantizers)
        quantizer = mimi.quantizer
        semantic = int(quantizer.num_semantic_quantizers)
        if not semantic <= self.num_quantizers <= int(quantizer.max_num_quantizers):
            raise ValueError("num_quantizers is outside Mimi's supported range")
        self.semantic_quantizers = semantic
        self.register_buffer("mean", mean.detach().float().reshape(1, 1, -1), persistent=False)
        self.register_buffer("std", std.detach().float().reshape(1, 1, -1), persistent=False)
        if self.mean.shape[-1] != 512 or self.std.shape != self.mean.shape:
            raise ValueError("Mimi normalization statistics must have width 512")
        if (self.std <= 0).any():
            raise ValueError("Mimi standard deviations must be positive")
        self.mimi.eval()
        if freeze_mimi:
            for parameter in self.mimi.parameters():
                parameter.requires_grad = False

    def unnormalize(self, normalized_btc: torch.Tensor) -> torch.Tensor:
        return normalized_btc * self.std.to(normalized_btc) + self.mean.to(normalized_btc)

    def normalize(self, raw_btc: torch.Tensor) -> torch.Tensor:
        return (raw_btc - self.mean.to(raw_btc)) / self.std.to(raw_btc)

    @torch.no_grad()
    def hard(self, normalized_btc: torch.Tensor) -> ProjectionResult:
        raw_bct = self.unnormalize(normalized_btc).transpose(1, 2)
        codes_kbt = self.mimi.quantizer.encode(raw_bct, self.num_quantizers)
        codes_bkt = codes_kbt.transpose(0, 1)
        projected_btc = self.mimi.quantizer.decode(codes_bkt).transpose(1, 2)
        return ProjectionResult(projected_btc=projected_btc, codes_btk=codes_bkt.transpose(1, 2))

    def soft(
        self,
        normalized_btc: torch.Tensor,
        temperature: float | Sequence[float] | torch.Tensor,
        *,
        minimum_temperature: float = 1e-4,
        chunk_size: int = 2048,
        return_probabilities: bool = False,
    ) -> ProjectionResult:
        raw_bct = self.unnormalize(normalized_btc).transpose(1, 2)
        temperatures = resolve_temperatures(
            temperature, self.num_quantizers, device=raw_bct.device, minimum=minimum_temperature
        )
        quantizer = self.mimi.quantizer
        semantic, semantic_probabilities = _soft_branch(
            quantizer.semantic_residual_vector_quantizer,
            raw_bct,
            self.semantic_quantizers,
            temperatures,
            0,
            chunk_size=chunk_size,
            return_probabilities=return_probabilities,
        )
        acoustic_count = self.num_quantizers - self.semantic_quantizers
        acoustic = torch.zeros_like(semantic)
        acoustic_probabilities: list[torch.Tensor] = []
        if acoustic_count:
            acoustic, acoustic_probabilities = _soft_branch(
                quantizer.acoustic_residual_vector_quantizer,
                raw_bct,
                acoustic_count,
                temperatures,
                self.semantic_quantizers,
                chunk_size=chunk_size,
                return_probabilities=return_probabilities,
            )
        return ProjectionResult(
            projected_btc=(semantic + acoustic).transpose(1, 2),
            probabilities=tuple(semantic_probabilities + acoustic_probabilities),
        )

    def straight_through(self, normalized_btc: torch.Tensor, temperature, **kwargs) -> ProjectionResult:
        soft = self.soft(normalized_btc, temperature, **kwargs)
        hard = self.hard(normalized_btc)
        projected = _HardForwardSoftBackward.apply(hard.projected_btc, soft.projected_btc)
        return ProjectionResult(projected, hard.codes_btk, soft.probabilities)

    def forward(self, normalized_btc: torch.Tensor, temperature=0.1, mode: str = "soft", **kwargs) -> ProjectionResult:
        if mode == "soft":
            return self.soft(normalized_btc, temperature, **kwargs)
        if mode == "straight_through":
            return self.straight_through(normalized_btc, temperature, **kwargs)
        if mode == "hard":
            return self.hard(normalized_btc)
        raise ValueError(f"unsupported projection mode: {mode}")
