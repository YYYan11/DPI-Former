from __future__ import annotations

from typing import Any, Mapping

import torch

from .data import FeatureScalers
from .models import DailyProcessTransformer, DailyYieldTransformer
from .transfer import ProcessRetainedYieldTransformer


def process_model_config(
    config: Mapping[str, Any],
    *,
    daily_dim: int,
    static_dim: int,
    scalers: FeatureScalers,
) -> dict[str, Any]:
    model = config["model"]
    return {
        "daily_dim": int(daily_dim),
        "static_dim": int(static_dim),
        "state_mean": scalers.state.mean.tolist(),
        "state_std": scalers.state.std.tolist(),
        "d_model": int(model["d_model"]),
        "nhead": int(model["nhead"]),
        "num_layers": int(model["num_layers"]),
        "dim_feedforward": int(model["dim_feedforward"]),
        "dropout": float(model["dropout"]),
        "max_len": int(model["max_len"]),
    }


def yield_model_config(process_config: Mapping[str, Any]) -> dict[str, Any]:
    return {
        name: process_config[name]
        for name in (
            "daily_dim",
            "static_dim",
            "d_model",
            "nhead",
            "num_layers",
            "dim_feedforward",
            "dropout",
            "max_len",
        )
    }


def build_process_model(config: Mapping[str, Any]) -> DailyProcessTransformer:
    return DailyProcessTransformer(**dict(config))


def build_yield_model(config: Mapping[str, Any]) -> DailyYieldTransformer:
    return DailyYieldTransformer(**dict(config))


def initialize_yield_encoder(
    yield_model: DailyYieldTransformer, process_model: DailyProcessTransformer
) -> list[str]:
    """Copy only architecture-compatible encoder tensors from process pretraining."""

    source = process_model.state_dict()
    destination = yield_model.state_dict()
    transferable_prefixes = (
        "daily_proj.",
        "static_proj.",
        "encoder.",
        "attention_score.",
    )
    copied = []
    for name, value in source.items():
        if name.startswith(transferable_prefixes) and name in destination:
            if destination[name].shape == value.shape:
                destination[name] = value.detach().clone()
                copied.append(name)
    yield_model.load_state_dict(destination)
    return copied


def build_transfer_model(
    process_config: Mapping[str, Any],
    process_state: Mapping[str, torch.Tensor],
    transfer_config: Mapping[str, Any],
) -> ProcessRetainedYieldTransformer:
    process_model = build_process_model(process_config)
    process_model.load_state_dict(process_state)
    yield_model = build_yield_model(yield_model_config(process_config))
    initialize_yield_encoder(yield_model, process_model)
    return ProcessRetainedYieldTransformer(
        yield_model,
        process_model,
        adapter_hidden_dim=int(transfer_config["adapter_hidden_dim"]),
        adapter_dropout=float(transfer_config["adapter_dropout"]),
        gate_max=float(transfer_config["gate_max"]),
        gate_initial_bias=float(transfer_config["gate_initial_bias"]),
    )


def restore_transfer_model(payload: Mapping[str, Any]) -> ProcessRetainedYieldTransformer:
    process_config = payload["process_model_config"]
    transfer_config = payload["transfer_model_config"]
    process_model = build_process_model(process_config)
    yield_model = build_yield_model(payload["yield_model_config"])
    model = ProcessRetainedYieldTransformer(
        yield_model,
        process_model,
        adapter_hidden_dim=int(transfer_config["adapter_hidden_dim"]),
        adapter_dropout=float(transfer_config["adapter_dropout"]),
        gate_max=float(transfer_config["gate_max"]),
        gate_initial_bias=float(transfer_config["gate_initial_bias"]),
    )
    model.load_state_dict(payload["model_state"])
    return model
