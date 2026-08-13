from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Chunk:
    start: int
    end: int
    context_start: int


def chunk_slices(length: int, chunk_frames: int, overlap_frames: int = 0) -> list[Chunk]:
    if length <= 0 or chunk_frames <= 0 or overlap_frames < 0 or overlap_frames >= chunk_frames:
        raise ValueError("invalid length, chunk size, or overlap")
    stride = chunk_frames - overlap_frames
    chunks = []
    start = 0
    while start < length:
        end = min(start + chunk_frames, length)
        chunks.append(Chunk(start=start, end=end, context_start=max(0, start - overlap_frames)))
        if end == length:
            break
        start += stride
    return chunks


def boundary_mask(length: int, chunk_frames: int, window: int = 1) -> torch.Tensor:
    if window < 1:
        raise ValueError("boundary window must be positive")
    mask = torch.zeros(length, dtype=torch.bool)
    for boundary in range(chunk_frames, length, chunk_frames):
        mask[max(0, boundary - window) : min(length, boundary + window)] = True
    return mask


def cross_chunk_loss(value: torch.Tensor, mask: torch.Tensor, chunk_frames: int, order: int = 0):
    if value.ndim != 3 or value.shape[:2] != mask.shape:
        raise ValueError("value must be [B,T,D] aligned with mask")
    if order not in (0, 1, 2):
        raise ValueError("order must be zero, one, or two")
    transformed = value
    valid = mask
    for _ in range(order):
        transformed = transformed[:, 1:] - transformed[:, :-1]
        valid = valid[:, 1:] & valid[:, :-1]
    indices = torch.arange(transformed.shape[1], device=value.device)
    boundary = ((indices + 1) % chunk_frames == 0) | (indices % chunk_frames == 0)
    selected = valid & boundary.unsqueeze(0)
    magnitude = transformed.square().mean(-1)
    weight = selected.to(magnitude)
    return (magnitude * weight).sum() / weight.sum().clamp_min(1.0)


def assert_no_future_leakage(context_end: int, generated_start: int) -> None:
    if context_end > generated_start:
        raise ValueError("streaming context contains future ground truth")
