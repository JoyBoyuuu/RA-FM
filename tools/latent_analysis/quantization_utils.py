from __future__ import annotations

import torch


@torch.no_grad()
def _trace_rvq(rvq, embeddings: torch.Tensor, chunk_size: int, num_layers: int | None = None) -> dict[str, torch.Tensor]:
    projected = rvq.input_proj(embeddings) if rvq.input_proj is not None else embeddings
    residual = projected.float()
    codes = []
    nearest_distances = []
    second_distances = []
    margins = []
    normalized_margins = []
    residual_norms = []
    layers = rvq.layers if num_layers is None else rvq.layers[:num_layers]
    for layer in layers:
        codebook = layer.codebook.embed.float()
        frames = residual.permute(0, 2, 1).reshape(-1, residual.shape[1])
        nearest_chunks = []
        second_chunks = []
        index_chunks = []
        for start in range(0, frames.shape[0], chunk_size):
            distance = torch.cdist(frames[start : start + chunk_size], codebook)
            values, indices = torch.topk(distance, k=2, largest=False, dim=-1)
            nearest_chunks.append(values[:, 0])
            second_chunks.append(values[:, 1])
            index_chunks.append(indices[:, 0])
        nearest = torch.cat(nearest_chunks).view(residual.shape[0], residual.shape[2])
        second = torch.cat(second_chunks).view(residual.shape[0], residual.shape[2])
        indices = torch.cat(index_chunks).view(residual.shape[0], residual.shape[2])
        quantized = layer.decode(indices).float()
        codes.append(indices)
        nearest_distances.append(nearest)
        second_distances.append(second)
        margin = second - nearest
        margins.append(margin)
        normalized_margins.append(margin / second.clamp_min(1e-8))
        residual_norms.append(torch.linalg.vector_norm(residual, dim=1))
        residual = residual - quantized
    return {
        "codes": torch.stack(codes, dim=1),
        "nearest_distance": torch.stack(nearest_distances, dim=1),
        "second_distance": torch.stack(second_distances, dim=1),
        "margin": torch.stack(margins, dim=1),
        "normalized_margin": torch.stack(normalized_margins, dim=1),
        "residual_norm": torch.stack(residual_norms, dim=1),
    }


@torch.no_grad()
def trace_split_rvq(quantizer, embeddings: torch.Tensor, num_quantizers: int, chunk_size: int = 2048) -> dict[str, torch.Tensor]:
    """Trace Mimi split RVQ using the exact semantic/acoustic residual paths.

    Args:
        embeddings: Raw pre-quantization Mimi tensor in [B, 512, T].
    """
    semantic_count = quantizer.num_semantic_quantizers
    if num_quantizers < semantic_count or num_quantizers > quantizer.max_num_quantizers:
        raise ValueError(f"num_quantizers={num_quantizers} is outside [{semantic_count}, {quantizer.max_num_quantizers}]")
    semantic = _trace_rvq(quantizer.semantic_residual_vector_quantizer, embeddings, chunk_size)
    pieces = {key: [value] for key, value in semantic.items()}
    acoustic_count = num_quantizers - semantic_count
    if acoustic_count:
        acoustic_rvq = quantizer.acoustic_residual_vector_quantizer
        acoustic = _trace_rvq(acoustic_rvq, embeddings, chunk_size, num_layers=acoustic_count)
        for key, value in acoustic.items():
            pieces[key].append(value)
    return {key: torch.cat(value, dim=1) for key, value in pieces.items()}


def code_flip_statistics(reference: torch.Tensor, perturbed: torch.Tensor) -> dict[str, torch.Tensor]:
    if reference.shape != perturbed.shape:
        raise ValueError(f"code shape mismatch: {reference.shape} vs {perturbed.shape}")
    changed = reference.ne(perturbed)
    return {
        "q0_flip": changed[:, 0].float().mean(dim=-1),
        "any_flip": changed.any(dim=1).float().mean(dim=-1),
        "changed_codebooks_mean": changed.float().sum(dim=1).mean(dim=-1),
        "hamming_mean": changed.float().mean(dim=(1, 2)),
        "full_tuple_agreement": (~changed.any(dim=1)).float().mean(dim=-1),
    }


def no_flip_auc(scales: torch.Tensor, flip_probabilities: torch.Tensor) -> float:
    x = scales.detach().float().abs()
    y = 1.0 - flip_probabilities.detach().float()
    order = torch.argsort(x)
    x, y = x[order], y[order]
    unique = torch.unique(x)
    averaged = torch.stack([y[x == value].mean() for value in unique])
    span = float((unique[-1] - unique[0]).item()) if len(unique) > 1 else 0.0
    return float(torch.trapz(averaged, unique).item() / span) if span > 0 else float(averaged.mean().item())
