#!/usr/bin/env bash
# Full HPC pipeline: raw CSVs → parquet → preprocess → train.
# Run from the project root after: uv sync
#
# Usage:
#   bash extras/run_hpc.sh                 # full Q1 data
#   bash extras/run_hpc.sh reduced         # sampled set (laptop-scale)
#   bash extras/run_hpc.sh full 512        # full data, batch size 512

set -euo pipefail
cd "$(dirname "$0")/.."   # this script lives in extras/; work from the project root

MODE="${1:-full}"
BATCH="${2:-256}"

echo "==> uv sync"
uv sync

if [[ "$MODE" == "full" ]]; then
  echo "==> prepare FULL training parquet from data_Q1_2026"
  uv run prepare_training_set.py --full --out data/training_full.parquet
  INPUT="data/training_full.parquet"
else
  echo "==> prepare REDUCED training parquet"
  uv run prepare_training_set.py --out data/training_reduced.parquet
  INPUT="data/training_reduced.parquet"
fi

echo "==> preprocess → artifacts/preprocessed_data.joblib"
uv run extras/preprocess.py --input "$INPUT" --out-dir artifacts

echo "==> train DNN (batch=$BATCH)"
uv run extras/train_dnn.py \
  --data artifacts/preprocessed_data.joblib \
  --out-dir artifacts \
  --batch-size "$BATCH" \
  --device auto \
  --workers 4

echo "==> done. Metrics: artifacts/training_metrics.pkl"
