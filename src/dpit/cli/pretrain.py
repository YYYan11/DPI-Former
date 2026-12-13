from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dpit.data import (
    ArchiveDataset,
    assert_group_isolation,
    fit_process_scalers,
    load_process_archive,
    load_split,
    sha256_file,
)
from dpit.factory import build_process_model, process_model_config
from dpit.io import (
    read_json,
    resolve_device,
    save_checkpoint,
    set_reproducible_seed,
    write_csv,
    write_json,
)
from dpit.losses import DailyLossWeights, GrowthPrior
from dpit.training import evaluate_yield_model, train_process_epoch


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Daily process-informed pretraining.")
    parser.add_argument("--config", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    config = read_json(args.config)
    seed = int(config["seed"])
    set_reproducible_seed(seed)
    device = resolve_device(str(config["device"]))

    data_path = Path(config["data"]["process_archive"])
    split_path = Path(config["data"]["source_split"])
    archive = load_process_archive(data_path)
    split = load_split(split_path, archive.sample_count)
    assert_group_isolation(archive.arrays["group_id"], split)
    scalers = fit_process_scalers(archive, split["train_idx"])

    train_set = ArchiveDataset(
        archive.arrays, split["train_idx"], scalers, include_process=True
    )
    val_set = ArchiveDataset(
        archive.arrays, split["val_idx"], scalers, include_process=True
    )
    train_loader = DataLoader(
        train_set,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=True,
        num_workers=int(config["training"]["num_workers"]),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["training"]["num_workers"]),
    )

    model_config = process_model_config(
        config,
        daily_dim=archive.arrays["daily"].shape[-1],
        static_dim=archive.arrays["static"].shape[-1],
        scalers=scalers,
    )
    model = build_process_model(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    growth_prior = GrowthPrior(**config["process"]["growth_prior"])
    stage_weights = torch.as_tensor(
        config["process"]["stage_weights"], dtype=torch.float32, device=device
    )
    loss_weights = DailyLossWeights(**config["process"]["loss_weights"])

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float | int]] = []
    best_state = None
    best_metrics = None
    best_epoch = 0
    stale_epochs = 0
    for epoch in range(1, int(config["training"]["epochs"]) + 1):
        training = train_process_epoch(
            model,
            train_loader,
            optimizer,
            device,
            growth_prior=growth_prior,
            stage_weights=stage_weights,
            loss_weights=loss_weights,
            gradient_clip=float(config["training"]["gradient_clip"]),
        )
        validation, _ = evaluate_yield_model(
            model, val_loader, scalers, device, retained_model=False
        )
        history.append(
            {
                "epoch": epoch,
                **{f"train_{name}": value for name, value in training.items()},
                **{f"val_{name}": value for name, value in validation.items()},
            }
        )
        if best_metrics is None or validation["rmse"] < best_metrics["rmse"]:
            best_metrics = validation
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        print(
            f"epoch={epoch:04d} train={training['total']:.6f} "
            f"val_r2={validation['r2']:.6f} val_rmse={validation['rmse']:.3f}"
        )
        if stale_epochs >= int(config["training"]["patience"]):
            break

    if best_state is None or best_metrics is None:
        raise RuntimeError("No valid model checkpoint was selected.")
    model.load_state_dict(best_state)
    final_val, predictions = evaluate_yield_model(
        model, val_loader, scalers, device, retained_model=False
    )
    checkpoint = {
        "format_version": 1,
        "kind": "daily_process_pretraining",
        "model_config": model_config,
        "model_state": model.state_dict(),
        "scalers": scalers.to_dict(),
        "daily_feature_names": list(archive.daily_feature_names),
        "static_feature_names": list(archive.static_feature_names),
        "growth_prior": config["process"]["growth_prior"],
        "stage_weights": config["process"]["stage_weights"],
        "loss_weights": config["process"]["loss_weights"],
        "selection": {"best_epoch": best_epoch, "validation": final_val},
        "protocol": {"test": "withheld_for_final_evaluation"},
        "provenance": {
            "process_archive_sha256": sha256_file(data_path),
            "source_split_sha256": sha256_file(split_path),
            "seed": seed,
        },
    }
    save_checkpoint(output_dir / "process_pretraining.pt", checkpoint)
    write_csv(output_dir / "training_history.csv", history)
    write_csv(output_dir / "validation_predictions.csv", predictions)
    write_json(
        output_dir / "metrics.json",
        {"validation": final_val, "test": {"status": "withheld_for_final_evaluation"}},
    )
    write_json(output_dir / "resolved_config.json", config)


if __name__ == "__main__":
    main()
