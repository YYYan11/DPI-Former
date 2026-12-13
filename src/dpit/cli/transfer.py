from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dpit.data import (
    ArchiveDataset,
    FeatureScalers,
    Standardizer,
    assert_feature_compatibility,
    assert_group_isolation,
    load_annual_archive,
    load_process_archive,
    load_split,
    sha256_file,
)
from dpit.factory import build_transfer_model, yield_model_config
from dpit.io import (
    load_checkpoint,
    read_json,
    resolve_device,
    save_checkpoint,
    set_reproducible_seed,
    write_csv,
    write_json,
)
from dpit.losses import DailyLossWeights, GrowthPrior
from dpit.training import evaluate_yield_model, train_transfer_epoch


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Process-retained annual yield transfer.")
    parser.add_argument("--config", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    config = read_json(args.config)
    seed = int(config["seed"])
    set_reproducible_seed(seed)
    device = resolve_device(str(config["device"]))

    process_checkpoint = load_checkpoint(config["data"]["process_checkpoint"], device)
    if process_checkpoint.get("kind") != "daily_process_pretraining":
        raise ValueError("Expected a daily process-pretraining checkpoint.")
    process_archive = load_process_archive(config["data"]["process_archive"])
    annual_archive = load_annual_archive(config["data"]["annual_archive"])
    assert_feature_compatibility(process_archive, annual_archive)
    if list(process_archive.daily_feature_names) != process_checkpoint["daily_feature_names"]:
        raise ValueError("Process feature schema differs from the frozen checkpoint.")

    source_split = load_split(
        config["data"]["source_split"], process_archive.sample_count
    )
    annual_split = load_split(
        config["data"]["annual_split"], annual_archive.sample_count
    )
    assert_group_isolation(process_archive.arrays["group_id"], source_split)
    assert_group_isolation(annual_archive.arrays["group_id"], annual_split)

    source_scalers = FeatureScalers.from_dict(process_checkpoint["scalers"])
    annual_yield_scaler = Standardizer.fit(
        annual_archive.arrays["yield_target"][annual_split["train_idx"]].reshape(-1, 1)
    )
    annual_scalers = FeatureScalers(
        daily=source_scalers.daily,
        static=source_scalers.static,
        yield_target=annual_yield_scaler,
        state=source_scalers.state,
    )
    training_config = config["training"]
    annual_train = ArchiveDataset(
        annual_archive.arrays,
        annual_split["train_idx"],
        annual_scalers,
        include_process=False,
    )
    annual_val = ArchiveDataset(
        annual_archive.arrays,
        annual_split["val_idx"],
        annual_scalers,
        include_process=False,
    )
    replay_train = ArchiveDataset(
        process_archive.arrays,
        source_split["train_idx"],
        source_scalers,
        include_process=True,
    )
    annual_train_loader = DataLoader(
        annual_train,
        batch_size=int(training_config["batch_size"]),
        shuffle=True,
        num_workers=int(training_config["num_workers"]),
    )
    annual_val_loader = DataLoader(
        annual_val,
        batch_size=int(training_config["batch_size"]),
        shuffle=False,
        num_workers=int(training_config["num_workers"]),
    )
    replay_loader = DataLoader(
        replay_train,
        batch_size=int(training_config["replay_batch_size"]),
        shuffle=True,
        num_workers=int(training_config["num_workers"]),
    )

    model = build_transfer_model(
        process_checkpoint["model_config"],
        process_checkpoint["model_state"],
        config["transfer_model"],
    ).to(device)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(training_config["learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )
    growth_prior = GrowthPrior(**process_checkpoint["growth_prior"])
    stage_weights = torch.as_tensor(
        process_checkpoint["stage_weights"], dtype=torch.float32, device=device
    )
    replay_loss_weights = DailyLossWeights(**process_checkpoint["loss_weights"])

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float | int]] = []
    best_state = None
    best_metrics = None
    best_epoch = 0
    stale_epochs = 0
    for epoch in range(1, int(training_config["epochs"]) + 1):
        training = train_transfer_epoch(
            model,
            annual_train_loader,
            replay_loader,
            optimizer,
            device,
            growth_prior=growth_prior,
            stage_weights=stage_weights,
            replay_loss_weights=replay_loss_weights,
            alignment_weight=float(training_config["alignment_weight"]),
            replay_weight=float(training_config["replay_weight"]),
            replay_interval=int(training_config["replay_interval"]),
            gradient_clip=float(training_config["gradient_clip"]),
        )
        validation, _ = evaluate_yield_model(
            model, annual_val_loader, annual_scalers, device, retained_model=True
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
        if stale_epochs >= int(training_config["patience"]):
            break

    if best_state is None or best_metrics is None:
        raise RuntimeError("No validation-selected transfer checkpoint was produced.")
    model.load_state_dict(best_state)
    final_val, predictions = evaluate_yield_model(
        model, annual_val_loader, annual_scalers, device, retained_model=True
    )
    checkpoint = {
        "format_version": 1,
        "kind": "process_retained_annual_transfer",
        "process_model_config": process_checkpoint["model_config"],
        "yield_model_config": yield_model_config(process_checkpoint["model_config"]),
        "transfer_model_config": config["transfer_model"],
        "model_state": model.state_dict(),
        "scalers": annual_scalers.to_dict(),
        "daily_feature_names": list(annual_archive.daily_feature_names),
        "static_feature_names": list(annual_archive.static_feature_names),
        "selection": {"best_epoch": best_epoch, "validation": final_val},
        "protocol": {
            "selection_phase": "validation_only",
            "test": "withheld_for_final_evaluation",
            "dssat_annual_input": False,
            "source_process_replay": int(training_config["replay_interval"]) > 0,
        },
        "provenance": {
            "process_checkpoint_sha256": sha256_file(config["data"]["process_checkpoint"]),
            "process_archive_sha256": sha256_file(config["data"]["process_archive"]),
            "annual_archive_sha256": sha256_file(config["data"]["annual_archive"]),
            "annual_split_sha256": sha256_file(config["data"]["annual_split"]),
            "seed": seed,
        },
    }
    save_checkpoint(output_dir / "annual_transfer.pt", checkpoint)
    write_csv(output_dir / "training_history.csv", history)
    write_csv(output_dir / "validation_predictions.csv", predictions)
    write_json(
        output_dir / "metrics.json",
        {"validation": final_val, "test": {"status": "withheld_for_final_evaluation"}},
    )
    write_json(output_dir / "resolved_config.json", config)


if __name__ == "__main__":
    main()
