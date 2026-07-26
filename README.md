# Drive-stats — failure prediction

Pipeline: raw daily CSVs → Parquet → preprocess → PyTorch DNN.

## Laptop vs HPC

| Machine | What to run |
|---------|-------------|
| Laptop (~16 GB RAM) | `prepare_training_set.py` (sampled) → `extras/preprocess.py` → `extras/train_dnn.py` / Notebook 05 |
| Strong / HPC | `bash extras/run_hpc.sh` (full Q1, no sampling) |

Raw `data_Q1_2026/` is ~11 GB and should **not** be loaded into pandas on a laptop.

## Transfer to a stronger machine

On this PC:

```powershell
powershell -File extras\pack_for_hpc.ps1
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
bash extras/run_hpc.sh

# Or step by step:
uv run prepare_training_set.py --full --out data/training_full.parquet
uv run extras/preprocess.py --input data/training_full.parquet
uv run extras/train_dnn.py --data artifacts/preprocessed_data.joblib --batch-size 256 --device cuda
```

CUDA tip: if `uv sync` pulled a CPU-only torch build:

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
```

## CLI tools

| Script | Role |
|--------|------|
| `prepare_training_set.py` | CSV days → Parquet (`--full` or `--healthy N`). Needed by Notebook 03 |
| `extras/preprocess.py` | Parquet → `artifacts/preprocessed_data.joblib` |
| `extras/train_dnn.py` | Train `ServerFailureNet`, write checkpoints + metrics |
| `extras/run_hpc.sh` | Runs the three steps above |
| `extras/pack_for_hpc.ps1` | Packs code + `data_Q1_2026` for transfer |

Notebooks `01`–`03` and `05` remain for exploration; on HPC prefer the CLI.
Everything the notebooks do **not** need lives in [extras/](extras/README.md);
running them is documented in [HOW_TO_RUN.md](HOW_TO_RUN.md).

## Outputs (`artifacts/`)

- `preprocessed_data.joblib` — train/val/test arrays
- `best_model.pth` — best validation checkpoint
- `training_history.pkl`, `training_metrics.pkl`, `model_config.pkl`
