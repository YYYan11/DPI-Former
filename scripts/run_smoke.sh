#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work_dir="$(mktemp -d "${TMPDIR:-/tmp}/dpi-former.XXXXXXXX")"
cd "$work_dir"
echo "Synthetic inputs and outputs: $work_dir"

dpit-make-example --output-dir data/example --seed 2027
dpit-pretrain --config "$repo/configs/pretrain.example.json"
dpit-transfer --config "$repo/configs/transfer.example.json"
dpit-evaluate \
  --checkpoint outputs/smoke_transfer/annual_transfer.pt \
  --annual-archive data/example/annual_yield.npz \
  --annual-split data/example/annual_split.npz \
  --split val \
  --output-dir outputs/smoke_validation
dpit-optimize --config "$repo/configs/decision.example.json"
echo "Validation predictions: $work_dir/outputs/smoke_validation"
echo "Irrigation schedules and audit: $work_dir/outputs/smoke_decision"
