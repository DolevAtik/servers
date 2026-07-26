"""Train ServerFailureNet on the NB03 / preprocess.py joblib bundle.

Usage (from the project root):
    uv run extras/train_dnn.py
    uv run extras/train_dnn.py --data artifacts/preprocessed_data.joblib --epochs 100 --batch-size 256
    uv run extras/train_dnn.py --device cuda
"""

from __future__ import annotations

import argparse
import copy
import os
import random
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent   # this script lives in extras/
DEFAULT_BUNDLE = ROOT / "artifacts" / "preprocessed_data.joblib"
DEFAULT_OUT = ROOT / "artifacts"


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA requested but not available")
        return torch.device("cuda")
    if requested == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise SystemExit("MPS requested but not available")
        return torch.device("mps")
    # auto
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def as_array(obj) -> np.ndarray:
    return np.asarray(obj.values if hasattr(obj, "values") else obj)


def load_bundle(path: Path) -> dict[str, np.ndarray]:
    keys = ("X_train", "X_validation", "X_test", "y_train", "y_validation", "y_test")
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or not all(k in bundle for k in keys):
        raise ValueError(f"{path} must be a dict with keys {keys}")
    return {k: as_array(bundle[k]) for k in keys}


class ServerFailureNet(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int = 1,
        hidden_dims: tuple[int, int, int] = (256, 128, 64),
        dropout_rate: float = 0.3,
    ) -> None:
        super().__init__()
        h1, h2, h3 = hidden_dims
        self.features = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.BatchNorm1d(h1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(h2, h3),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(h3, output_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class EarlyStopping:
    def __init__(
        self,
        patience: int,
        checkpoint_path: Path,
        min_delta: float = 1e-5,
    ) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.checkpoint_path = checkpoint_path
        self.best_loss = float("inf")
        self.best_epoch = 0
        self.counter = 0
        self.should_stop = False
        self.best_state: dict[str, torch.Tensor] | None = None

    def step(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        improved = val_loss < self.best_loss - self.min_delta
        if improved:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.counter = 0
            self.best_state = copy.deepcopy(
                {k: v.detach().cpu() for k, v in model.state_dict().items()}
            )
            torch.save(self.best_state, self.checkpoint_path)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return improved

    def restore_best(self, model: nn.Module) -> None:
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    is_training = optimizer is not None
    model.train(is_training)
    running_loss = 0.0
    running_correct = 0
    running_total = 0
    n_samples = 0

    with torch.set_grad_enabled(is_training):
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            if is_training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            if is_training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
            bs = batch_x.size(0)
            running_loss += loss.item() * bs
            n_samples += bs
            preds = (torch.sigmoid(logits) >= 0.5).float()
            running_correct += int((preds == batch_y).sum().item())
            running_total += batch_y.numel()

    return (
        running_loss / max(n_samples, 1),
        running_correct / running_total if running_total else float("nan"),
    )


@torch.no_grad()
def predict_proba(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    for batch_x, _ in loader:
        logits = model(batch_x.to(device, non_blocking=True))
        chunks.append(torch.sigmoid(logits).cpu().numpy().ravel())
    return np.concatenate(chunks)


def train(args: argparse.Namespace) -> int:
    set_seed(args.seed)
    device = select_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"device={device}  torch={torch.__version__}")
    if device.type == "cuda":
        print(f"gpu={torch.cuda.get_device_name(0)}")

    splits = load_bundle(Path(args.data))
    # np.array (not asarray) so each split is a single contiguous, writable copy
    # that torch.from_numpy can then wrap in place — one copy, not two.
    X_train = np.array(splits["X_train"], dtype=np.float32, order="C")
    X_val = np.array(splits["X_validation"], dtype=np.float32, order="C")
    X_test = np.array(splits["X_test"], dtype=np.float32, order="C")
    y_train = np.asarray(splits["y_train"]).ravel().astype(np.float32)
    y_val = np.asarray(splits["y_validation"]).ravel().astype(np.float32)
    y_test = np.asarray(splits["y_test"]).ravel().astype(np.float32)

    print(
        f"shapes train/val/test = {X_train.shape} / {X_val.shape} / {X_test.shape}  "
        f"pos_rate_train={y_train.mean():.4f}"
    )

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).unsqueeze(1))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val).unsqueeze(1))
    test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test).unsqueeze(1))

    pin = device.type == "cuda"
    # A trailing batch of exactly one row makes BatchNorm1d raise in train mode,
    # so drop it — and only it — when the split size works out that way.
    drop_last = len(train_ds) % args.batch_size == 1
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=pin,
        drop_last=drop_last,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=pin
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=pin
    )

    hidden = tuple(args.hidden_dims)
    model = ServerFailureNet(
        input_dim=X_train.shape[1],
        hidden_dims=hidden,  # type: ignore[arg-type]
        dropout_rate=args.dropout,
    ).to(device)

    n_pos = float((y_train == 1).sum())
    n_neg = float((y_train == 0).sum())
    pos_weight_value = n_neg / max(n_pos, 1.0)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    best_path = out_dir / "best_model.pth"
    early = EarlyStopping(patience=args.patience, checkpoint_path=best_path)
    history: dict[str, list[float]] = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
        "epoch_seconds": [],
    }

    print(
        f"params={sum(p.numel() for p in model.parameters() if p.requires_grad):,}  "
        f"pos_weight={pos_weight_value:.2f}  epochs<={args.epochs}  batch={args.batch_size}"
    )
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        t_epoch = time.perf_counter()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, None)
        sec = time.perf_counter() - t_epoch
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_acc)
        history["val_accuracy"].append(val_acc)
        history["epoch_seconds"].append(sec)

        improved = early.step(val_loss, model, epoch)
        mark = " *best*" if improved else f"  patience {early.counter}/{early.patience}"
        print(
            f"Epoch {epoch:>3}/{args.epochs} | "
            f"train {train_loss:.5f}/{train_acc:.4f} | "
            f"val {val_loss:.5f}/{val_acc:.4f} | {sec:5.2f}s{mark}"
        )
        if early.should_stop:
            print(f"Early stopping at epoch {epoch}")
            break

    early.restore_best(model)
    train_time = time.perf_counter() - t0

    proba = predict_proba(model, test_loader, device)
    pred = (proba >= 0.5).astype(int)
    y_true = y_test.astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)) if len(np.unique(y_true)) == 2 else None,
    }
    print("Test metrics:", metrics)

    joblib.dump(history, out_dir / "training_history.pkl")
    joblib.dump(
        {
            "architecture": "ServerFailureNet",
            "input_dim": int(X_train.shape[1]),
            "hidden_dims": list(hidden),
            "dropout_rate": args.dropout,
            "batch_size": args.batch_size,
            "max_epochs": args.epochs,
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay,
            "patience": args.patience,
            "pos_weight": pos_weight_value,
            "device": str(device),
            "torch_version": torch.__version__,
            "data_source": str(args.data),
            "seed": args.seed,
        },
        out_dir / "model_config.pkl",
    )
    joblib.dump(
        {
            "test_metrics": metrics,
            "best_epoch": early.best_epoch,
            "best_validation_loss": early.best_loss,
            "epochs_run": len(history["epoch"]),
            "training_time_seconds": train_time,
            "n_train": len(X_train),
            "n_val": len(X_val),
            "n_test": len(X_test),
        },
        out_dir / "training_metrics.pkl",
    )
    print(f"saved artifacts under {out_dir}  (best epoch={early.best_epoch}, {train_time:.1f}s)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument(
        "--hidden-dims",
        type=int,
        nargs=3,
        default=[256, 128, 64],
        metavar=("H1", "H2", "H3"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
    )
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    return train(args)


if __name__ == "__main__":
    sys.exit(main())
