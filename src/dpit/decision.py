from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import numpy as np
import torch


@dataclass(frozen=True)
class FieldDecisionBounds:
    """Single-field support bounds; not a shared-canal hydraulic capacity."""

    daily_max_mm: float
    seasonal_max_mm: float
    training_event_days: tuple[int, ...]
    trust_region_days: tuple[int, ...]
    canal_available_days: tuple[int, ...]
    allocation_windows: tuple[tuple[int, ...], ...]
    allocation_caps_mm: tuple[float, ...]
    capacity_source: str
    shared_canal_capacity_status: str = "not_available"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def contiguous_windows(days: Iterable[int]) -> tuple[tuple[int, ...], ...]:
    ordered = sorted({int(day) for day in days})
    if not ordered:
        return ()
    windows: list[list[int]] = [[ordered[0]]]
    for day in ordered[1:]:
        if day == windows[-1][-1] + 1:
            windows[-1].append(day)
        else:
            windows.append([day])
    return tuple(tuple(window) for window in windows)


def derive_field_bounds(
    train_irrigation_mm: np.ndarray,
    canal_available_days: Sequence[int],
    *,
    trust_radius_days: int = 7,
) -> FieldDecisionBounds:
    """Derive field-level decision limits from training support only."""

    irrigation = np.asarray(train_irrigation_mm, dtype=np.float32)
    if irrigation.ndim != 2:
        raise ValueError("train_irrigation_mm must have shape [sample, day].")
    positive = irrigation[irrigation > 1e-6]
    if positive.size == 0:
        raise ValueError("Training data contain no positive irrigation depth.")
    seq_len = irrigation.shape[1]
    event_days = tuple(
        int(index + 1)
        for index in np.flatnonzero(np.any(irrigation > 1e-6, axis=0))
    )
    trust_days: set[int] = set()
    for day in event_days:
        trust_days.update(
            range(max(1, day - trust_radius_days), min(seq_len, day + trust_radius_days) + 1)
        )
    canal_days = tuple(
        sorted({int(day) for day in canal_available_days if 1 <= int(day) <= seq_len})
    )
    windows = contiguous_windows(canal_days)
    caps = tuple(
        float(irrigation[:, np.asarray(window) - 1].sum(axis=1).max(initial=0.0))
        for window in windows
    )
    return FieldDecisionBounds(
        daily_max_mm=float(positive.max()),
        seasonal_max_mm=float(irrigation.sum(axis=1).max()),
        training_event_days=event_days,
        trust_region_days=tuple(sorted(trust_days)),
        canal_available_days=canal_days,
        allocation_windows=windows,
        allocation_caps_mm=caps,
        capacity_source=(
            "training-split empirical single-field allocation bounds; "
            "not measured shared-canal volumetric capacity"
        ),
    )


def make_day_mask(days: Sequence[int], seq_len: int) -> np.ndarray:
    mask = np.zeros(int(seq_len), dtype=np.float32)
    for day in days:
        if 1 <= int(day) <= seq_len:
            mask[int(day) - 1] = 1.0
    return mask


def project_irrigation(
    logits: torch.Tensor,
    allowed_mask: torch.Tensor,
    bounds: FieldDecisionBounds,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Differentiably map free logits to the single-field feasible set."""

    if logits.ndim != 2:
        raise ValueError("logits must have shape [batch, day].")
    if allowed_mask.ndim == 1:
        allowed = allowed_mask.unsqueeze(0).expand(logits.shape[0], -1)
    elif allowed_mask.shape == logits.shape:
        allowed = allowed_mask
    else:
        raise ValueError("allowed_mask must have shape [day] or [batch, day].")
    plan = allowed.to(logits) * float(bounds.daily_max_mm) * torch.sigmoid(logits)
    for days, cap in zip(bounds.allocation_windows, bounds.allocation_caps_mm):
        index = torch.as_tensor(days, device=logits.device, dtype=torch.long) - 1
        if float(cap) <= 0.0:
            plan = plan.index_fill(1, index, 0.0)
            continue
        values = plan.index_select(1, index)
        scale = torch.clamp(float(cap) / (values.sum(dim=1, keepdim=True) + eps), max=1.0)
        plan = plan.index_copy(1, index, values * scale)
    seasonal_scale = torch.clamp(
        float(bounds.seasonal_max_mm) / (plan.sum(dim=1, keepdim=True) + eps), max=1.0
    )
    return plan * seasonal_scale


def hard_audit(
    irrigation_mm: np.ndarray,
    canal_mask: np.ndarray,
    bounds: FieldDecisionBounds,
    *,
    tolerance_mm: float = 1e-4,
) -> dict[str, np.ndarray]:
    """Audit every hard constraint independently after optimization."""

    plan = np.asarray(irrigation_mm, dtype=np.float64)
    mask = np.asarray(canal_mask, dtype=np.float64)
    if plan.ndim != 2 or mask.shape != (plan.shape[1],):
        raise ValueError("Expected plan [sample, day] and canal_mask [day].")
    off_depth = plan * (1.0 - mask.reshape(1, -1))
    off_events = (off_depth > tolerance_mm).sum(axis=1)
    off_window_mm = off_depth.sum(axis=1)
    daily_excess = np.maximum(plan - bounds.daily_max_mm, 0.0).sum(axis=1)
    allocation_excess = np.zeros(plan.shape[0], dtype=np.float64)
    for days, cap in zip(bounds.allocation_windows, bounds.allocation_caps_mm):
        allocation_excess += np.maximum(
            plan[:, np.asarray(days) - 1].sum(axis=1) - float(cap), 0.0
        )
    seasonal_excess = np.maximum(plan.sum(axis=1) - bounds.seasonal_max_mm, 0.0)
    all_zero = (
        (off_events == 0)
        & (off_window_mm <= tolerance_mm)
        & (daily_excess <= tolerance_mm)
        & (allocation_excess <= tolerance_mm)
        & (seasonal_excess <= tolerance_mm)
    )
    return {
        "off_window_event_count": off_events.astype(np.int64),
        "off_window_mm": off_window_mm,
        "daily_depth_excess_mm": daily_excess,
        "field_allocation_excess_mm": allocation_excess,
        "seasonal_excess_mm": seasonal_excess,
        "all_available_hard_checks_zero": all_zero,
    }
