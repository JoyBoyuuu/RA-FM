"""Trainable-module contracts for CA-TCFM experiments.

The functions in this file intentionally identify modules through the public
Flow-SLM object graph instead of parameter-name prefixes.  This makes shared
parameters (notably FlowLoss.net == decoder.output_proj) easy to detect and
prevents the optimizer from receiving a parameter twice.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Iterable

import torch


def _parameters(modules: Iterable[torch.nn.Module]) -> list[torch.nn.Parameter]:
    output: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for module in modules:
        for parameter in module.parameters():
            if id(parameter) not in seen:
                output.append(parameter)
                seen.add(id(parameter))
    return output


def full_flowslm_groups(model: torch.nn.Module) -> OrderedDict[str, list[torch.nn.Parameter]]:
    """Return every module trained by the original Flow-SLM objective.

    Mimi and static normalization buffers are deliberately excluded.
    """
    pipeline = model.gslm_pipeline
    decoder = pipeline.decoder
    raw = OrderedDict(
        input_projection=_parameters([decoder.input_proj]),
        transformer=_parameters([decoder.decoder.layers, decoder.decoder.norm]),
        semantic_embeddings=_parameters(
            [pipeline.embed] + ([pipeline.token_embed] if hasattr(pipeline, "token_embed") else [])
        ),
        semantic_head=_parameters(
            [decoder.aux_output_proj] if hasattr(decoder, "aux_output_proj") else []
        ),
        flowhead=_parameters([decoder.output_proj]),
        cfg_embedding=_parameters([model.loss_fn.null_emb]),
    )
    # A shared tensor is an error: it would receive two optimizer updates.
    owner: dict[int, str] = {}
    for group, parameters in raw.items():
        for parameter in parameters:
            previous = owner.setdefault(id(parameter), group)
            if previous != group:
                raise RuntimeError(f"parameter appears in both {previous} and {group}")
    return raw


def configure_full_flowslm_trainable(model: torch.nn.Module) -> OrderedDict[str, list[torch.nn.Parameter]]:
    for parameter in model.parameters():
        parameter.requires_grad = False
    groups = full_flowslm_groups(model)
    for parameters in groups.values():
        for parameter in parameters:
            parameter.requires_grad = True
    return groups


def configure_flowhead_only(model: torch.nn.Module) -> OrderedDict[str, list[torch.nn.Parameter]]:
    for parameter in model.parameters():
        parameter.requires_grad = False
    groups = OrderedDict(flowhead=_parameters([model.gslm_pipeline.decoder.output_proj]))
    for parameter in groups["flowhead"]:
        parameter.requires_grad = True
    return groups


def group_parameter_counts(groups: OrderedDict[str, list[torch.nn.Parameter]]) -> dict[str, int]:
    counts = {name: sum(parameter.numel() for parameter in parameters) for name, parameters in groups.items()}
    counts["trainable"] = sum(counts.values())
    return counts


def assert_exact_trainable_coverage(model: torch.nn.Module, groups) -> None:
    grouped = {id(parameter) for parameters in groups.values() for parameter in parameters}
    trainable = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    if grouped != trainable:
        raise AssertionError(
            f"optimizer/trainable mismatch: missing={len(trainable-grouped)} extra={len(grouped-trainable)}"
        )
    mimi_trainable = [
        name for name, parameter in model.gslm_pipeline.ssl_model.named_parameters()
        if parameter.requires_grad
    ]
    if mimi_trainable:
        raise AssertionError(f"Mimi must be frozen in family A: {mimi_trainable[:5]}")


def optimizer_groups(groups, learning_rates: dict[str, float]):
    missing = set(groups) - set(learning_rates)
    if missing:
        raise ValueError(f"missing learning rates for groups: {sorted(missing)}")
    return [
        {"params": parameters, "lr": float(learning_rates[name]), "name": name}
        for name, parameters in groups.items() if parameters
    ]
