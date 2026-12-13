from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from torch.utils.data import Dataset

from .losses import FLUX_NAMES
from .models import STATE_NAMES


PROCESS_REQUIRED = {
    "daily",
    "static",
    "sequence_mask",
    "yield_target",
    "states",
    "state_mask",
    "state_confidence",
    "fluxes",
    "flux_mask",
    "stage_index",
    "stage_mask",
    "group_id",
    "daily_feature_names",
    "static_feature_names",
}
ANNUAL_REQUIRED = {
    "daily",
    "static",
    "sequence_mask",
    "yield_target",
    "group_id",
    "daily_feature_names",
    "static_feature_names",
}
SPLIT_REQUIRED = {"train_idx", "val_idx", "test_idx"}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def _feature_names(values: np.ndarray) -> tuple[str, ...]:
    return tuple(str(value) for value in values.tolist())


def _validate_common(arrays: Mapping[str, np.ndarray], required: set[str]) -> None:
    missing = sorted(required.difference(arrays))
    if missing:
        raise ValueError(f"Archive is missing required arrays: {missing}")
    daily = arrays["daily"]
    static = arrays["static"]
    mask = arrays["sequence_mask"]
    target = arrays["yield_target"]
    if daily.ndim != 3 or static.ndim != 2:
        raise ValueError("daily must be [sample, day, feature] and static [sample, feature].")
    if mask.shape != daily.shape[:2]:
        raise ValueError("sequence_mask must match the first two daily dimensions.")
    if target.shape not in {(daily.shape[0],), (daily.shape[0], 1)}:
        raise ValueError("yield_target must contain one value per sample.")
    if static.shape[0] != daily.shape[0] or arrays["group_id"].shape[0] != daily.shape[0]:
        raise ValueError("All sample-level arrays must contain the same number of rows.")
    if len(_feature_names(arrays["daily_feature_names"])) != daily.shape[-1]:
        raise ValueError("daily_feature_names does not match daily feature width.")
    if len(_feature_names(arrays["static_feature_names"])) != static.shape[-1]:
        raise ValueError("static_feature_names does not match static feature width.")
    if not np.all(np.asarray(mask).sum(axis=1) > 0):
        raise ValueError("Every sample must contain at least one valid day.")
    for name in ("daily", "static", "yield_target"):
        if not np.isfinite(arrays[name]).all():
            raise ValueError(f"{name} contains NaN or infinite values.")


@dataclass(frozen=True)
class ProcessArchive:
    arrays: dict[str, np.ndarray]

    @property
    def daily_feature_names(self) -> tuple[str, ...]:
        return _feature_names(self.arrays["daily_feature_names"])

    @property
    def static_feature_names(self) -> tuple[str, ...]:
        return _feature_names(self.arrays["static_feature_names"])

    @property
    def sample_count(self) -> int:
        return int(self.arrays["daily"].shape[0])


@dataclass(frozen=True)
class AnnualArchive:
    arrays: dict[str, np.ndarray]

    @property
    def daily_feature_names(self) -> tuple[str, ...]:
        return _feature_names(self.arrays["daily_feature_names"])

    @property
    def static_feature_names(self) -> tuple[str, ...]:
        return _feature_names(self.arrays["static_feature_names"])

    @property
    def sample_count(self) -> int:
        return int(self.arrays["daily"].shape[0])


def load_process_archive(path: str | Path) -> ProcessArchive:
    arrays = load_npz(path)
    _validate_common(arrays, PROCESS_REQUIRED)
    sample, day = arrays["daily"].shape[:2]
    expected_state = (sample, day, len(STATE_NAMES))
    expected_flux = (sample, day, len(FLUX_NAMES))
    for name in ("states", "state_mask", "state_confidence"):
        if arrays[name].shape != expected_state:
            raise ValueError(f"{name} must have shape {expected_state}.")
    for name in ("fluxes", "flux_mask"):
        if arrays[name].shape != expected_flux:
            raise ValueError(f"{name} must have shape {expected_flux}.")
    for name in ("stage_index", "stage_mask"):
        if arrays[name].shape != (sample, day):
            raise ValueError(f"{name} must have shape {(sample, day)}.")
    return ProcessArchive(arrays)


def load_annual_archive(path: str | Path) -> AnnualArchive:
    arrays = load_npz(path)
    _validate_common(arrays, ANNUAL_REQUIRED)
    return AnnualArchive(arrays)


def load_split(path: str | Path, sample_count: int) -> dict[str, np.ndarray]:
    arrays = load_npz(path)
    missing = sorted(SPLIT_REQUIRED.difference(arrays))
    if missing:
        raise ValueError(f"Split archive is missing: {missing}")
    result: dict[str, np.ndarray] = {}
    seen: list[np.ndarray] = []
    for name in sorted(SPLIT_REQUIRED):
        index = np.asarray(arrays[name], dtype=np.int64).reshape(-1)
        if index.size == 0 or index.min() < 0 or index.max() >= sample_count:
            raise ValueError(f"{name} contains an empty or out-of-range index set.")
        if np.unique(index).size != index.size:
            raise ValueError(f"{name} contains duplicate indices.")
        result[name] = index
        seen.append(index)
    merged = np.concatenate(seen)
    if np.unique(merged).size != merged.size:
        raise ValueError("Train, validation, and test indices overlap.")
    return result


def assert_group_isolation(group_id: np.ndarray, split: Mapping[str, np.ndarray]) -> None:
    groups = {
        name: set(np.asarray(group_id)[index].tolist()) for name, index in split.items()
    }
    names = sorted(groups)
    for left_position, left in enumerate(names):
        for right in names[left_position + 1 :]:
            overlap = groups[left].intersection(groups[right])
            if overlap:
                raise ValueError(f"Group leakage between {left} and {right}: {len(overlap)} groups.")


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "Standardizer":
        array = np.asarray(values, dtype=np.float64)
        return cls(
            mean=array.mean(axis=0).astype(np.float32),
            std=np.maximum(array.std(axis=0), 1e-6).astype(np.float32),
        )

    def transform(self, values: np.ndarray) -> np.ndarray:
        return ((np.asarray(values) - self.mean) / self.std).astype(np.float32)

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values) * self.std + self.mean).astype(np.float32)

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, values: Mapping[str, object]) -> "Standardizer":
        return cls(
            mean=np.asarray(values["mean"], dtype=np.float32),
            std=np.asarray(values["std"], dtype=np.float32),
        )


@dataclass(frozen=True)
class FeatureScalers:
    daily: Standardizer
    static: Standardizer
    yield_target: Standardizer
    state: Standardizer

    def to_dict(self) -> dict[str, dict[str, list[float]]]:
        return {
            "daily": self.daily.to_dict(),
            "static": self.static.to_dict(),
            "yield_target": self.yield_target.to_dict(),
            "state": self.state.to_dict(),
        }

    @classmethod
    def from_dict(cls, values: Mapping[str, Mapping[str, object]]) -> "FeatureScalers":
        return cls(**{name: Standardizer.from_dict(values[name]) for name in cls.__annotations__})


def fit_process_scalers(archive: ProcessArchive, train_idx: np.ndarray) -> FeatureScalers:
    arrays = archive.arrays
    sequence_mask = arrays["sequence_mask"][train_idx].astype(bool)
    daily = arrays["daily"][train_idx][sequence_mask]
    static = arrays["static"][train_idx]
    yield_target = arrays["yield_target"][train_idx].reshape(-1, 1)
    state_mask = arrays["state_mask"][train_idx] > 0
    state_values = arrays["states"][train_idx]
    state_mean = []
    state_std = []
    for state_index in range(len(STATE_NAMES)):
        selected = state_values[..., state_index][state_mask[..., state_index]]
        if selected.size == 0:
            raise ValueError(f"No training labels for state {STATE_NAMES[state_index]}.")
        state_mean.append(float(selected.mean()))
        state_std.append(max(float(selected.std()), 1e-6))
    return FeatureScalers(
        daily=Standardizer.fit(daily),
        static=Standardizer.fit(static),
        yield_target=Standardizer.fit(yield_target),
        state=Standardizer(np.asarray(state_mean, np.float32), np.asarray(state_std, np.float32)),
    )


def assert_feature_compatibility(
    process: ProcessArchive, annual: AnnualArchive
) -> None:
    if process.daily_feature_names != annual.daily_feature_names:
        raise ValueError("Daily deployable feature names or ordering differ across domains.")
    if process.static_feature_names != annual.static_feature_names:
        raise ValueError("Static deployable feature names or ordering differ across domains.")


class ArchiveDataset(Dataset):
    """Torch dataset with train-fitted feature transforms and physical process targets."""

    def __init__(
        self,
        arrays: Mapping[str, np.ndarray],
        indices: np.ndarray,
        scalers: FeatureScalers,
        *,
        include_process: bool,
    ) -> None:
        self.arrays = arrays
        self.indices = np.asarray(indices, dtype=np.int64)
        self.scalers = scalers
        self.include_process = include_process

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        index = int(self.indices[item])
        result = {
            "sample_index": torch.tensor(index, dtype=torch.long),
            "daily": torch.from_numpy(
                self.scalers.daily.transform(self.arrays["daily"][index])
            ),
            "static": torch.from_numpy(
                self.scalers.static.transform(self.arrays["static"][index])
            ),
            "sequence_mask": torch.from_numpy(
                self.arrays["sequence_mask"][index].astype(np.bool_)
            ),
            "yield_target": torch.from_numpy(
                self.scalers.yield_target.transform(
                    np.asarray(self.arrays["yield_target"][index]).reshape(1)
                )
            ),
        }
        if self.include_process:
            for name in (
                "states",
                "state_mask",
                "state_confidence",
                "fluxes",
                "flux_mask",
                "stage_index",
                "stage_mask",
            ):
                value = self.arrays[name][index]
                if name == "stage_index":
                    result[name] = torch.from_numpy(value.astype(np.int64))
                else:
                    result[name] = torch.from_numpy(value.astype(np.float32))
        return result
