from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DAILY_FEATURES = (
    "day_sin",
    "day_cos",
    "rainfall_mm",
    "solar_radiation_mj_m2",
    "tmax_c",
    "tmin_c",
    "irrigation_mm",
    "nitrogen_kg_ha_day",
)
STATE_NAMES = ("soil_water", "et", "water_sufficiency", "biomass", "lai")
FLUX_NAMES = (
    "rainfall",
    "irrigation",
    "runoff_prior",
    "drainage_prior",
    "et_potential",
    "solar_radiation",
)
STATIC_FEATURES = (
    "soil_clay_fraction",
    "soil_sand_fraction",
    "field_capacity_fraction",
    "nitrogen_kg_ha",
    "phosphorus_kg_ha",
    "potassium_kg_ha",
)


def _group_split(group_id: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
    groups = np.unique(group_id)
    rng.shuffle(groups)
    train_end = max(1, int(round(0.70 * len(groups))))
    val_end = max(train_end + 1, int(round(0.85 * len(groups))))
    partitions = {
        "train_idx": groups[:train_end],
        "val_idx": groups[train_end:val_end],
        "test_idx": groups[val_end:],
    }
    return {
        name: np.flatnonzero(np.isin(group_id, selected)).astype(np.int64)
        for name, selected in partitions.items()
    }


def _simulate(
    sample_count: int, days: int, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    day = np.arange(days, dtype=np.float32)
    phase = 2.0 * np.pi * day / max(days, 1)
    daily = np.zeros((sample_count, days, len(DAILY_FEATURES)), dtype=np.float32)
    static = np.zeros((sample_count, len(STATIC_FEATURES)), dtype=np.float32)
    states = np.zeros((sample_count, days, len(STATE_NAMES)), dtype=np.float32)
    fluxes = np.zeros((sample_count, days, len(FLUX_NAMES)), dtype=np.float32)
    stage_index = np.minimum((day / max(days / 4.0, 1.0)).astype(np.int64), 3)

    for sample in range(sample_count):
        clay = rng.uniform(0.18, 0.36)
        sand = rng.uniform(0.28, 0.52)
        field_capacity = rng.uniform(0.24, 0.34)
        nitrogen = rng.uniform(90.0, 190.0)
        phosphorus = rng.uniform(30.0, 90.0)
        potassium = rng.uniform(25.0, 80.0)
        static[sample] = [clay, sand, field_capacity, nitrogen, phosphorus, potassium]

        rainfall = rng.gamma(0.7, 4.0, size=days) * (rng.random(days) < 0.28)
        solar = 18.0 + 6.0 * np.sin(phase - 0.5) + rng.normal(0.0, 1.1, days)
        tmax = 28.0 + 7.0 * np.sin(phase - 0.8) + rng.normal(0.0, 0.8, days)
        tmin = tmax - rng.uniform(8.0, 13.0, size=days)
        irrigation = np.zeros(days, dtype=np.float32)
        for event_day in rng.choice(np.arange(5, days - 3), size=4, replace=False):
            irrigation[event_day] = rng.uniform(18.0, 42.0)
        nitrogen_daily = np.zeros(days, dtype=np.float32)
        nitrogen_daily[[3, days // 3]] = nitrogen * np.asarray([0.55, 0.45])
        daily[sample] = np.column_stack(
            [np.sin(phase), np.cos(phase), rainfall, solar, tmax, tmin, irrigation, nitrogen_daily]
        )

        soil_water = field_capacity * 420.0
        biomass = 25.0
        for t in range(days):
            et_potential = max(0.0, 0.10 * (tmax[t] - tmin[t]) + 0.055 * solar[t])
            water_sufficiency = float(np.clip(soil_water / (field_capacity * 420.0), 0.0, 1.0))
            et = et_potential * water_sufficiency
            water_input = rainfall[t] + irrigation[t]
            runoff = max(water_input - 28.0, 0.0) * 0.18
            provisional = soil_water + water_input - et - runoff
            drainage = max(provisional - field_capacity * 450.0, 0.0)
            soil_water = max(2.0, provisional - drainage)
            stage = int(stage_index[t])
            lai_potential = 0.15 + 3.4 / (1.0 + np.exp(-(t - 0.34 * days) / 5.0))
            lai = max(0.05, lai_potential * water_sufficiency * (1.0 - 0.45 * max(t / days - 0.78, 0.0)))
            rue = (1.2, 1.5, 1.7, 0.9)[stage]
            senescence = (0.0, 0.0, 0.002, 0.012)[stage]
            growth = 10.0 * rue * 0.48 * max(solar[t], 0.0) * (1.0 - np.exp(-0.55 * lai))
            biomass = max(0.0, biomass + growth * water_sufficiency - senescence * biomass)
            states[sample, t] = [soil_water, et, water_sufficiency, biomass, lai]
            fluxes[sample, t] = [rainfall[t], irrigation[t], runoff, drainage, et_potential, solar[t]]

    yield_target = 0.36 * states[:, -1, 3] + rng.normal(0.0, 70.0, sample_count)
    return {
        "daily": daily,
        "static": static,
        "sequence_mask": np.ones((sample_count, days), dtype=np.float32),
        "yield_target": yield_target.astype(np.float32).reshape(-1, 1),
        "states": states,
        "state_mask": np.ones_like(states, dtype=np.float32),
        "state_confidence": np.ones_like(states, dtype=np.float32),
        "fluxes": fluxes,
        "flux_mask": np.ones_like(fluxes, dtype=np.float32),
        "stage_index": np.broadcast_to(stage_index, (sample_count, days)).copy(),
        "stage_mask": np.ones((sample_count, days), dtype=np.float32),
        "group_id": np.repeat(np.arange((sample_count + 1) // 2), 2)[:sample_count].astype(np.int64),
        "daily_feature_names": np.asarray(DAILY_FEATURES, dtype="U48"),
        "static_feature_names": np.asarray(STATIC_FEATURES, dtype="U48"),
    }


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create non-evidentiary synthetic smoke data.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/example"))
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--days", type=int, default=64)
    parser.add_argument("--source-samples", type=int, default=72)
    parser.add_argument("--annual-samples", type=int, default=96)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    source = _simulate(args.source_samples, args.days, rng)
    annual_full = _simulate(args.annual_samples, args.days, rng)
    annual = {
        name: annual_full[name]
        for name in (
            "daily",
            "static",
            "sequence_mask",
            "yield_target",
            "group_id",
            "daily_feature_names",
            "static_feature_names",
        )
    }
    np.savez_compressed(args.output_dir / "process_source.npz", **source)
    np.savez_compressed(args.output_dir / "annual_yield.npz", **annual)
    np.savez_compressed(
        args.output_dir / "source_split.npz", **_group_split(source["group_id"], rng)
    )
    np.savez_compressed(
        args.output_dir / "annual_split.npz", **_group_split(annual["group_id"], rng)
    )
    calendar = {
        "status": "synthetic_example_only",
        "policy_year": 2023,
        "available_days": [
            day for start in (6, 20, 34, 48) for day in range(start, min(start + 4, args.days + 1))
        ],
        "recurrence_claim": False,
    }
    with (args.output_dir / "canal_calendar.json").open("w", encoding="utf-8") as handle:
        json.dump(calendar, handle, indent=2)
        handle.write("\n")
    print(f"Synthetic example written to {args.output_dir}")


if __name__ == "__main__":
    main()
