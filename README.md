# Drive-stats — failure prediction

Pipeline: raw daily CSVs → Parquet → preprocess → PyTorch DNN.

## Laptop vs HPC

| Machine | What to run |
|---------|-------------|
| Laptop (~16 GB RAM) | `prepare_training_set.py` (sampled) → `preprocess.py` → `train_dnn.py` / Notebook 05 |
| Strong / HPC | `bash run_hpc.sh` (full Q1, no sampling) |

Raw `data_Q1_2026/` is ~11 GB and should **not** be loaded into pandas on a laptop.

## Transfer to a stronger machine

On this PC:

```powershell
powershell -File pack_for_hpc.ps1
# optional: -OutDir D:\transfer\servers_hpc
# optional: -IncludeReducedParquet   # also copy the small sampled table
# optional: -SkipRawData             # code only
```

Copy the folder `servers_hpc_pack` (or your `-OutDir`) to the remote host
(scp / rsync / USB / Drive).

On the remote host:

```bash
cd servers_hpc_pack   # or wherever you put it
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync

# Full Q1 train (recommended on HPC)
bash run_hpc.sh

# Or step by step:
uv run prepare_training_set.py --full --out data/training_full.parquet
uv run preprocess.py --input data/training_full.parquet
uv run train_dnn.py --data artifacts/preprocessed_data.joblib --batch-size 256 --device cuda
```

CUDA tip: if `uv sync` pulled a CPU-only torch build:

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
```

## CLI tools

| Script | Role |
|--------|------|
| `prepare_training_set.py` | CSV days → Parquet (`--full` or `--healthy N`) |
| `preprocess.py` | Parquet → `artifacts/preprocessed_data.joblib` |
| `train_dnn.py` | Train `ServerFailureNet`, write checkpoints + metrics |
| `run_hpc.sh` | Runs the three steps above |
| `pack_for_hpc.ps1` | Packs code + `data_Q1_2026` for transfer |

Notebooks `01`–`03` and `05` remain for exploration; on HPC prefer the CLI.

## Outputs (`artifacts/`)

- `preprocessed_data.joblib` — train/val/test arrays
- `best_model.pth` — best validation checkpoint
- `training_history.pkl`, `training_metrics.pkl`, `model_config.pkl`
