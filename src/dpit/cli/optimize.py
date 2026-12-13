from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from dpit.data import FeatureScalers, load_annual_archive, load_split, sha256_file
from dpit.decision import (
    FieldDecisionBounds,
    derive_field_bounds,
    hard_audit,
    make_day_mask,
    project_irrigation,
)
from dpit.factory import restore_transfer_model
from dpit.io import load_checkpoint, read_json, resolve_device, set_reproducible_seed, write_csv, write_json


def _mode_bounds(bounds: FieldDecisionBounds, mode: str) -> FieldDecisionBounds:
    if mode == "full_hard":
        return bounds
    return FieldDecisionBounds(
        daily_max_mm=bounds.daily_max_mm,
        seasonal_max_mm=bounds.seasonal_max_mm,
        training_event_days=bounds.training_event_days,
        trust_region_days=bounds.trust_region_days,
        canal_available_days=bounds.canal_available_days,
        allocation_windows=(),
        allocation_caps_mm=(),
        capacity_source="allocation-window caps disabled for this ablation",
    )


def _predict_physical_yield(
    model,
    daily: torch.Tensor,
    static: torch.Tensor,
    mask: torch.Tensor,
    irrigation: torch.Tensor,
    irrigation_index: int,
    scalers: FeatureScalers,
) -> torch.Tensor:
    modified = daily.clone()
    mean = float(scalers.daily.mean[irrigation_index])
    std = float(scalers.daily.std[irrigation_index])
    modified[..., irrigation_index] = (irrigation - mean) / std
    normalized = model.predict(modified, static, mask)["yield"].squeeze(-1)
    return normalized * float(scalers.yield_target.std[0]) + float(
        scalers.yield_target.mean[0]
    )


def _search(
    model,
    daily: torch.Tensor,
    static: torch.Tensor,
    sequence_mask: torch.Tensor,
    allowed: torch.Tensor,
    bounds: FieldDecisionBounds,
    irrigation_index: int,
    scalers: FeatureScalers,
    *,
    retention: float,
    steps: int,
    learning_rate: float,
    penalty: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    logits = torch.zeros(daily.shape[:2], device=daily.device, requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=learning_rate)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        plan = project_irrigation(logits, allowed, bounds)
        prediction = _predict_physical_yield(
            model, daily, static, sequence_mask, plan, irrigation_index, scalers
        )
        (-prediction.mean()).backward()
        optimizer.step()
    with torch.no_grad():
        maximum_plan = project_irrigation(logits, allowed, bounds)
        maximum_yield = _predict_physical_yield(
            model, daily, static, sequence_mask, maximum_plan, irrigation_index, scalers
        )
        target = float(retention) * maximum_yield

    minimum_logits = logits.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([minimum_logits], lr=learning_rate)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        plan = project_irrigation(minimum_logits, allowed, bounds)
        prediction = _predict_physical_yield(
            model, daily, static, sequence_mask, plan, irrigation_index, scalers
        )
        normalized_water = plan.sum(dim=1) / max(bounds.seasonal_max_mm, 1e-6)
        shortfall = torch.relu(target - prediction) / target.abs().clamp_min(1.0)
        (normalized_water + float(penalty) * shortfall.square()).mean().backward()
        optimizer.step()
    with torch.no_grad():
        plan = project_irrigation(minimum_logits, allowed, bounds)
        prediction = _predict_physical_yield(
            model, daily, static, sequence_mask, plan, irrigation_index, scalers
        )
    return (
        plan.cpu().numpy(),
        prediction.cpu().numpy(),
        maximum_yield.cpu().numpy(),
    )


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Canal-feasible irrigation search.")
    parser.add_argument("--config", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    config = read_json(args.config)
    set_reproducible_seed(int(config["seed"]))
    device = resolve_device(str(config["device"]))
    checkpoint_path = Path(config["data"]["annual_checkpoint"])
    archive_path = Path(config["data"]["annual_archive"])
    split_path = Path(config["data"]["annual_split"])
    payload = load_checkpoint(checkpoint_path, device)
    if payload["provenance"]["annual_archive_sha256"] != sha256_file(archive_path):
        raise ValueError("Annual archive hash differs from the frozen response model.")
    archive = load_annual_archive(archive_path)
    split = load_split(split_path, archive.sample_count)
    scalers = FeatureScalers.from_dict(payload["scalers"])
    irrigation_name = str(config["decision"]["irrigation_feature"])
    irrigation_index = archive.daily_feature_names.index(irrigation_name)
    train_irrigation = archive.arrays["daily"][split["train_idx"], :, irrigation_index]
    canal_days = tuple(int(day) for day in config["decision"]["canal_available_days"])
    bounds = derive_field_bounds(
        train_irrigation,
        canal_days,
        trust_radius_days=int(config["decision"]["trust_radius_days"]),
    )
    evaluation_indices = split[str(config["decision"]["sample_split"]) + "_idx"]
    maximum_samples = int(config["decision"]["maximum_samples"])
    evaluation_indices = evaluation_indices[:maximum_samples]
    daily_raw = archive.arrays["daily"][evaluation_indices]
    static_raw = archive.arrays["static"][evaluation_indices]
    daily = torch.from_numpy(scalers.daily.transform(daily_raw)).to(device)
    static = torch.from_numpy(scalers.static.transform(static_raw)).to(device)
    sequence_mask = torch.from_numpy(
        archive.arrays["sequence_mask"][evaluation_indices].astype(np.bool_)
    ).to(device)
    model = restore_transfer_model(payload).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    schedule_rows = []
    summary_rows = []
    audit_rows = []
    seq_len = daily.shape[1]
    for mode in config["decision"]["modes"]:
        mode_bounds = _mode_bounds(bounds, mode)
        if mode == "no_canal":
            allowed_days = bounds.trust_region_days
        elif mode == "dates_only":
            allowed_days = canal_days
        elif mode == "full_hard":
            allowed_days = tuple(
                sorted(set(canal_days).intersection(bounds.trust_region_days))
            )
        else:
            raise ValueError(f"Unknown decision mode: {mode}")
        allowed = torch.from_numpy(make_day_mask(tuple(allowed_days), seq_len)).to(device)
        for retention in config["decision"]["retentions"]:
            plan, predicted_yield, maximum_yield = _search(
                model,
                daily,
                static,
                sequence_mask,
                allowed,
                mode_bounds,
                irrigation_index,
                scalers,
                retention=float(retention),
                steps=int(config["optimization"]["steps"]),
                learning_rate=float(config["optimization"]["learning_rate"]),
                penalty=float(config["optimization"]["yield_shortfall_penalty"]),
            )
            target = float(retention) * maximum_yield
            success = predicted_yield + float(config["optimization"]["yield_tolerance"]) >= target
            audit = hard_audit(
                plan,
                make_day_mask(canal_days, seq_len),
                bounds,
            )
            for row, sample_index in enumerate(evaluation_indices):
                schedule_rows.extend(
                    {
                        "mode": mode,
                        "retention": float(retention),
                        "sample_index": int(sample_index),
                        "day": day + 1,
                        "irrigation_mm": float(plan[row, day]),
                    }
                    for day in range(seq_len)
                )
                audit_rows.append(
                    {
                        "mode": mode,
                        "retention": float(retention),
                        "sample_index": int(sample_index),
                        **{
                            name: bool(values[row]) if values.dtype == np.bool_ else float(values[row])
                            for name, values in audit.items()
                        },
                    }
                )
            summary_rows.append(
                {
                    "mode": mode,
                    "retention": float(retention),
                    "sample_count": int(len(evaluation_indices)),
                    "mean_maximum_yield": float(maximum_yield.mean()),
                    "mean_predicted_yield": float(predicted_yield.mean()),
                    "mean_irrigation_mm": float(plan.sum(axis=1).mean()),
                    "target_success_rate": float(success.mean()),
                    "all_hard_checks_zero_rate": float(
                        audit["all_available_hard_checks_zero"].mean()
                    ),
                }
            )
    write_csv(output_dir / "irrigation_schedules.csv", schedule_rows)
    write_csv(output_dir / "decision_summary.csv", summary_rows)
    write_csv(output_dir / "hard_audit.csv", audit_rows)
    write_json(
        output_dir / "decision_metadata.json",
        {
            "status": "counterfactual_policy_analysis",
            "fixed_calendar_policy_year": config["decision"]["calendar_policy_year"],
            "calendar_recurs_annually": False,
            "reference_definition": (
                "water reduction relative to the mode-specific maximum-predicted-yield "
                "feasible solution"
            ),
            "field_bounds": bounds.to_dict(),
            "response_checkpoint_sha256": sha256_file(checkpoint_path),
        },
    )


if __name__ == "__main__":
    main()
