from __future__ import annotations

import torch
import torch.nn.functional as F

from .quantization import squared_distances


def codebook_weights(count: int, mode: str, device, dtype) -> torch.Tensor:
    if mode == "uniform":
        value = torch.ones(count, device=device, dtype=dtype)
    elif mode == "early_heavy":
        value = torch.linspace(2.0, 0.5, count, device=device, dtype=dtype)
    elif mode == "late_heavy":
        value = torch.linspace(0.5, 2.0, count, device=device, dtype=dtype)
    else:
        raise ValueError(f"unsupported codebook weighting: {mode}")
    return value / value.mean()


def _masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weight = mask.reshape(-1).to(value)
    return (value.reshape(-1) * weight).sum() / weight.sum().clamp_min(1.0)


def _branch_objective(
    rvq,
    predicted_bct: torch.Tensor,
    target_bct: torch.Tensor,
    mask: torch.Tensor,
    *,
    num_layers: int,
    temperature: float,
    margin: float,
    weights: torch.Tensor,
    offset: int,
) -> tuple[dict[str, torch.Tensor], list[torch.Tensor]]:
    predicted = rvq.input_proj(predicted_bct) if rvq.input_proj is not None else predicted_bct
    with torch.no_grad():
        target = rvq.input_proj(target_bct) if rvq.input_proj is not None else target_bct
    predicted = predicted.float()
    target = target.float()
    output = {name: predicted.new_tensor(0.0) for name in ("qce", "margin", "transition")}
    target_codes = []
    batch, _, frames = predicted.shape
    for local_index, layer in enumerate(rvq.layers[:num_layers]):
        codebook = layer.codebook.embed.detach().float()
        predicted_flat = predicted.transpose(1, 2).reshape(-1, predicted.shape[1])
        target_flat = target.transpose(1, 2).reshape(-1, target.shape[1])
        distances = squared_distances(predicted_flat, codebook)
        with torch.no_grad():
            target_distance = squared_distances(target_flat, codebook)
            target_index = target_distance.argmin(-1)
        weight = weights[offset + local_index]
        qce = F.cross_entropy(-distances / temperature, target_index, reduction="none")
        output["qce"] = output["qce"] + weight * _masked_mean(qce, mask)

        target_d = distances.gather(1, target_index.unsqueeze(1)).squeeze(1)
        negative_distances = distances.clone()
        negative_distances.scatter_(1, target_index.unsqueeze(1), torch.inf)
        negative_d = negative_distances.min(1).values
        output["margin"] = output["margin"] + weight * _masked_mean(
            F.relu(margin + target_d - negative_d), mask
        )

        probabilities = torch.softmax(-distances / temperature, -1).view(batch, frames, -1)
        target_bt = target_index.view(batch, frames)
        target_codes.append(target_bt)
        if frames > 1:
            predicted_change = 1.0 - (probabilities[:, 1:] * probabilities[:, :-1]).sum(-1)
            target_change = target_bt[:, 1:].ne(target_bt[:, :-1]).float()
            pair_mask = mask[:, 1:] & mask[:, :-1]
            transition = F.binary_cross_entropy(
                predicted_change.clamp(1e-6, 1.0 - 1e-6), target_change, reduction="none"
            )
            output["transition"] = output["transition"] + weight * _masked_mean(
                transition, pair_mask
            )

        with torch.no_grad():
            predicted_index = distances.argmin(-1)
            predicted_code = F.embedding(predicted_index, codebook).view(batch, frames, -1).transpose(1, 2)
            target_code = F.embedding(target_index, codebook).view(batch, frames, -1).transpose(1, 2)
        predicted = predicted - predicted_code
        target = target - target_code
    return output, target_codes


def split_rvq_objective(
    mimi,
    predicted_btc: torch.Tensor,
    target_btc: torch.Tensor,
    mask: torch.Tensor,
    *,
    num_quantizers: int = 16,
    temperature: float = 0.1,
    margin: float = 0.1,
    weighting: str = "uniform",
) -> dict[str, torch.Tensor]:
    """Differentiable per-stage losses following Mimi's exact split branches."""
    if predicted_btc.shape != target_btc.shape or predicted_btc.shape[:2] != mask.shape:
        raise ValueError("predicted, target, and mask shapes must align")
    quantizer = mimi.quantizer
    semantic_count = int(quantizer.num_semantic_quantizers)
    maximum = int(quantizer.max_num_quantizers)
    if not semantic_count <= num_quantizers <= maximum:
        raise ValueError(f"num_quantizers outside [{semantic_count}, {maximum}]")
    predicted_bct = predicted_btc.transpose(1, 2)
    target_bct = target_btc.transpose(1, 2)
    weights = codebook_weights(num_quantizers, weighting, predicted_btc.device, torch.float32)
    semantic, semantic_codes = _branch_objective(
        quantizer.semantic_residual_vector_quantizer,
        predicted_bct,
        target_bct,
        mask,
        num_layers=semantic_count,
        temperature=temperature,
        margin=margin,
        weights=weights,
        offset=0,
    )
    acoustic_count = num_quantizers - semantic_count
    acoustic = {name: predicted_btc.new_tensor(0.0) for name in semantic}
    acoustic_codes = []
    if acoustic_count:
        acoustic, acoustic_codes = _branch_objective(
            quantizer.acoustic_residual_vector_quantizer,
            predicted_bct,
            target_bct,
            mask,
            num_layers=acoustic_count,
            temperature=temperature,
            margin=margin,
            weights=weights,
            offset=semantic_count,
        )
    scale = float(num_quantizers)
    return {
        "qce": (semantic["qce"] + acoustic["qce"]) / scale,
        "margin": (semantic["margin"] + acoustic["margin"]) / scale,
        "transition": (semantic["transition"] + acoustic["transition"]) / scale,
        "target_codes": torch.stack(semantic_codes + acoustic_codes, dim=-1),
    }
