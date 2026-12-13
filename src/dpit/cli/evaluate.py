from __future__ import annotations

import argparse
from pathlib import Path

from torch.utils.data import DataLoader

from dpit.data import ArchiveDataset, FeatureScalers, load_annual_archive, load_split, sha256_file
from dpit.factory import restore_transfer_model
from dpit.io import load_checkpoint, resolve_device, write_csv, write_json
from dpit.training import evaluate_yield_model


FINAL_TEST_CONFIRMATION = "FROZEN_FINAL_TEST"


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a frozen annual checkpoint.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--annual-archive", required=True, type=Path)
    parser.add_argument("--annual-split", required=True, type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--confirm", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    if args.split == "test" and args.confirm != FINAL_TEST_CONFIRMATION:
        raise SystemExit(
            "Test is sealed. Re-run only after model/seed selection is frozen, with "
            f"--confirm {FINAL_TEST_CONFIRMATION}."
        )
    device = resolve_device(args.device)
    payload = load_checkpoint(args.checkpoint, device)
    if payload.get("kind") != "process_retained_annual_transfer":
        raise ValueError("Checkpoint is not a process-retained annual model.")
    if payload["provenance"]["annual_archive_sha256"] != sha256_file(args.annual_archive):
        raise ValueError("Annual archive hash differs from the validation-selection run.")
    if payload["provenance"]["annual_split_sha256"] != sha256_file(args.annual_split):
        raise ValueError("Annual split hash differs from the validation-selection run.")

    archive = load_annual_archive(args.annual_archive)
    split = load_split(args.annual_split, archive.sample_count)
    if list(archive.daily_feature_names) != payload["daily_feature_names"]:
        raise ValueError("Daily feature schema differs from the frozen checkpoint.")
    scalers = FeatureScalers.from_dict(payload["scalers"])
    split_name = "val_idx" if args.split == "val" else "test_idx"
    dataset = ArchiveDataset(
        archive.arrays, split[split_name], scalers, include_process=False
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    model = restore_transfer_model(payload).to(device)
    metrics, predictions = evaluate_yield_model(
        model, loader, scalers, device, retained_model=True
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / f"{args.split}_predictions.csv", predictions)
    write_json(
        args.output_dir / "metrics.json",
        {
            args.split: metrics,
            "protocol": {
                "checkpoint_sha256": sha256_file(args.checkpoint),
                "annual_archive_sha256": sha256_file(args.annual_archive),
                "annual_split_sha256": sha256_file(args.annual_split),
                "test_confirmation_required": args.split == "test",
            },
        },
    )
    print(metrics)


if __name__ == "__main__":
    main()
