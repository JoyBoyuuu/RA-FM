"""Exact Flow-SLM q0 sequence likelihood and semantic-side hashing."""

import hashlib
from collections import defaultdict

import torch


FLOWHEAD_PREFIXES = (
    "gslm_pipeline.decoder.output_proj.",
    "loss_fn.",
)


def first_q0_head(token_logits, future_heads):
    if future_heads < 1:
        raise ValueError("future_heads must be positive")
    if token_logits.shape[-1] % future_heads:
        raise ValueError("semantic-logit dimension is not divisible by future_heads")
    return torch.chunk(token_logits, future_heads, dim=-1)[0]


def q0_sequence_log_likelihood(token_logits, tokens, token_mask, future_heads, codebook_size):
    """Return unnormalized first-head q0 log likelihood and valid token counts."""
    logits = first_q0_head(token_logits, future_heads).float()
    length = min(logits.shape[1], tokens.shape[1], token_mask.shape[1])
    logits = logits[:, :length]
    targets = tokens[:, :length, 0].long()
    valid = token_mask[:, :length].bool() & targets.ge(0) & targets.lt(codebook_size)
    safe_targets = targets.clamp(0, codebook_size - 1)
    token_log_probs = torch.log_softmax(logits[..., :codebook_size], dim=-1).gather(
        -1, safe_targets.unsqueeze(-1)
    ).squeeze(-1)
    scores = (token_log_probs * valid).sum(dim=1)
    return scores, valid.sum(dim=1), token_log_probs, valid


@torch.no_grad()
def score_waveforms(model, waveforms, waveform_lengths):
    outputs = model.gslm_pipeline(waveforms, waveform_lengths)
    token_logits, tokens, token_mask = outputs[3], outputs[4], outputs[5]
    if token_logits is None or tokens is None or token_mask is None:
        raise RuntimeError("checkpoint does not expose semantic-token predictions")
    return q0_sequence_log_likelihood(
        token_logits,
        tokens,
        token_mask,
        int(model.conf.model.extra_future_tokens),
        int(model.gslm_pipeline.ssl_model.model.config.codebook_size),
    )


def is_semantic_side_parameter(name):
    return not name.startswith(FLOWHEAD_PREFIXES)


def semantic_parameter_group(name):
    if name.startswith("gslm_pipeline.ssl_model."):
        return "mimi_encoder"
    if name.startswith("gslm_pipeline.decoder.aux_output_proj."):
        return "semantic_predictor"
    if name.startswith("gslm_pipeline.decoder."):
        return "transformer_context"
    return "semantic_conditioning"


def _update_tensor(hasher, name, tensor):
    value = tensor.detach().cpu().contiguous()
    hasher.update(name.encode())
    hasher.update(str(value.dtype).encode())
    hasher.update(str(tuple(value.shape)).encode())
    hasher.update(value.view(torch.uint8).numpy().tobytes())


def semantic_parameter_hashes(model):
    overall = hashlib.sha256()
    groups = defaultdict(hashlib.sha256)
    counts = defaultdict(int)
    for name, parameter in sorted(model.named_parameters(), key=lambda item: item[0]):
        if not is_semantic_side_parameter(name):
            continue
        _update_tensor(overall, name, parameter)
        group = semantic_parameter_group(name)
        _update_tensor(groups[group], name, parameter)
        counts[group] += parameter.numel()
    return {
        "overall_sha256": overall.hexdigest(),
        "groups": {name: hasher.hexdigest() for name, hasher in sorted(groups.items())},
        "parameter_counts": dict(sorted(counts.items())),
        "definition": "All named parameters except FlowHead/output_proj and loss_fn aliases.",
    }
