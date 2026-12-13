from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import FeatureScalers
from .losses import (
    DailyLossWeights,
    GrowthPrior,
    daily_process_components,
    daily_process_objective,
)
from .metrics import regression_metrics
from .models import DailyProcessTransformer
from .transfer import ProcessRetainedYieldTransformer, representation_alignment_loss


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {name: value.to(device) for name, value in batch.items()}


def process_batch_objective(
    model: DailyProcessTransformer,
    batch: dict[str, torch.Tensor],
    *,
    growth_prior: GrowthPrior,
    stage_weights: torch.Tensor,
    loss_weights: DailyLossWeights,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    outputs = model(batch["daily"], batch["static"], batch["sequence_mask"])
    components = daily_process_components(
        outputs,
        yield_target=batch["yield_target"],
        state_target=batch["states"],
        state_mask=batch["state_mask"],
        state_confidence=batch["state_confidence"],
        state_std=model.state_transform.state_std,
        fluxes=batch["fluxes"],
        flux_mask=batch["flux_mask"],
        stage_index=batch["stage_index"],
        stage_mask=batch["stage_mask"],
        growth_prior=growth_prior,
        stage_weights=stage_weights,
    )
    total, yield_term, process_term = daily_process_objective(components, loss_weights)
    return total, {**components, "yield_objective": yield_term, "process_objective": process_term}


@torch.no_grad()
def evaluate_yield_model(
    model: torch.nn.Module,
    loader: DataLoader,
    scalers: FeatureScalers,
    device: torch.device,
    *,
    retained_model: bool,
) -> tuple[dict[str, float], list[dict[str, float | int]]]:
    model.eval()
    truth: list[np.ndarray] = []
    prediction: list[np.ndarray] = []
    sample_indices: list[np.ndarray] = []
    for raw_batch in loader:
        batch = move_batch(raw_batch, device)
        outputs = (
            model.predict(batch["daily"], batch["static"], batch["sequence_mask"])
            if retained_model
            else model(batch["daily"], batch["static"], batch["sequence_mask"])
        )
        truth.append(batch["yield_target"].detach().cpu().numpy())
        prediction.append(outputs["yield"].detach().cpu().numpy())
        sample_indices.append(batch["sample_index"].detach().cpu().numpy())
    normalized_truth = np.concatenate(truth).reshape(-1, 1)
    normalized_prediction = np.concatenate(prediction).reshape(-1, 1)
    physical_truth = scalers.yield_target.inverse(normalized_truth).reshape(-1)
    physical_prediction = scalers.yield_target.inverse(normalized_prediction).reshape(-1)
    indices = np.concatenate(sample_indices).reshape(-1)
    rows = [
        {"sample_index": int(index), "y_true": float(y_true), "y_pred": float(y_pred)}
        for index, y_true, y_pred in zip(indices, physical_truth, physical_prediction)
    ]
    return regression_metrics(physical_truth, physical_prediction), rows


def train_process_epoch(
    model: DailyProcessTransformer,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    growth_prior: GrowthPrior,
    stage_weights: torch.Tensor,
    loss_weights: DailyLossWeights,
    gradient_clip: float,
) -> dict[str, float]:
    model.train()
    totals: dict[str, float] = {}
    batches = 0
    for raw_batch in loader:
        batch = move_batch(raw_batch, device)
        optimizer.zero_grad(set_to_none=True)
        total, components = process_batch_objective(
            model,
            batch,
            growth_prior=growth_prior,
            stage_weights=stage_weights,
            loss_weights=loss_weights,
        )
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()
        totals["total"] = totals.get("total", 0.0) + float(total.detach())
        for name, value in components.items():
            totals[name] = totals.get(name, 0.0) + float(value.detach())
        batches += 1
    return {name: value / max(batches, 1) for name, value in totals.items()}


def _cycle(loader: DataLoader) -> Iterable[dict[str, torch.Tensor]]:
    while True:
        yield from loader


def train_transfer_epoch(
    model: ProcessRetainedYieldTransformer,
    annual_loader: DataLoader,
    replay_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    growth_prior: GrowthPrior,
    stage_weights: torch.Tensor,
    replay_loss_weights: DailyLossWeights,
    alignment_weight: float,
    replay_weight: float,
    replay_interval: int,
    gradient_clip: float,
) -> dict[str, float]:
    """Train annual yield batches with independent source-domain process replay."""

    model.train()
    replay_batches = _cycle(replay_loader)
    totals = {"total": 0.0, "yield": 0.0, "alignment": 0.0, "replay": 0.0}
    count = 0
    for step, raw_batch in enumerate(annual_loader, start=1):
        batch = move_batch(raw_batch, device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(batch["daily"], batch["static"], batch["sequence_mask"])
        yield_loss = F.mse_loss(outputs["yield"], batch["yield_target"])
        alignment = representation_alignment_loss(outputs)
        objective = yield_loss + float(alignment_weight) * alignment
        replay_value = objective.new_zeros(())
        if replay_interval > 0 and step % replay_interval == 0:
            replay_batch = move_batch(next(replay_batches), device)
            replay_outputs = model.adaptive_process_model(
                replay_batch["daily"],
                replay_batch["static"],
                replay_batch["sequence_mask"],
            )
            components = daily_process_components(
                replay_outputs,
                yield_target=replay_batch["yield_target"],
                state_target=replay_batch["states"],
                state_mask=replay_batch["state_mask"],
                state_confidence=replay_batch["state_confidence"],
                state_std=model.adaptive_process_model.state_transform.state_std,
                fluxes=replay_batch["fluxes"],
                flux_mask=replay_batch["flux_mask"],
                stage_index=replay_batch["stage_index"],
                stage_mask=replay_batch["stage_mask"],
                growth_prior=growth_prior,
                stage_weights=stage_weights,
            )
            _, _, replay_value = daily_process_objective(components, replay_loss_weights)
            objective = objective + float(replay_weight) * replay_value
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()
        totals["total"] += float(objective.detach())
        totals["yield"] += float(yield_loss.detach())
        totals["alignment"] += float(alignment.detach())
        totals["replay"] += float(replay_value.detach())
        count += 1
    return {name: value / max(count, 1) for name, value in totals.items()}
