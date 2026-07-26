"""CLI preprocessing (Notebook 03 logic) for drive failure prediction.

Reads a Parquet table, fits a sklearn ColumnTransformer on the train split
only, and writes the six-key bundle that train_dnn.py / Notebook 05 expect.

Usage (from the project root):
    uv run extras/preprocess.py
    uv run extras/preprocess.py --input data/training_full.parquet
    uv run extras/preprocess.py --input data/training_reduced.parquet --out-dir artifacts
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent   # this script lives in extras/
DEFAULT_INPUT = ROOT / "data" / "training_reduced.parquet"
DEFAULT_OUT = ROOT / "artifacts"
TARGET = "failure"
RANDOM_SEED = 42
ID_UNIQUE_RATIO = 0.95
MAX_ONEHOT_CARDINALITY = 100
RARE_LEVEL_MIN_FRACTION = 0.001


def expand_datetime(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "date" not in out.columns:
        return out
    dates = pd.to_datetime(out["date"], errors="coerce")
    out["date_year"] = dates.dt.year
    out["date_month"] = dates.dt.month
    out["date_day"] = dates.dt.day
    out["date_hour"] = dates.dt.hour.fillna(0).astype("int64")
    out["date_dayofweek"] = dates.dt.dayofweek
    out["date_is_weekend"] = (dates.dt.dayofweek >= 5).astype("int64")
    return out.drop(columns=["date"])


def screen_columns(frame: pd.DataFrame, protected: set[str]) -> list[str]:
    keep: list[str] = []
    n = len(frame)
    for col in frame.columns:
        if col in protected:
            keep.append(col)
            continue
        series = frame[col]
        if series.isna().all():
            continue
        nunique = series.nunique(dropna=True)
        if nunique <= 1:
            continue
        if nunique / max(n, 1) >= ID_UNIQUE_RATIO and series.dtype == object:
            continue
        keep.append(col)
    return keep


def detect_feature_types(
    frame: pd.DataFrame, exclude: set[str]
) -> tuple[list[str], list[str], list[str]]:
    numeric, boolean, categorical = [], [], []
    for col in frame.columns:
        if col in exclude:
            continue
        series = frame[col]
        if pd.api.types.is_bool_dtype(series):
            boolean.append(col)
        elif pd.api.types.is_numeric_dtype(series):
            nunique = series.nunique(dropna=True)
            if nunique <= 2:
                boolean.append(col)
            else:
                numeric.append(col)
        else:
            categorical.append(col)
    return numeric, boolean, categorical


def build_pipeline(
    numeric: list[str],
    boolean: list[str],
    binary_cats: list[str],
    multi_cats: list[str],
) -> Pipeline:
    transformers = []
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if boolean:
        transformers.append(
            (
                "binary",
                Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))]),
                boolean,
            )
        )
    if binary_cats:
        transformers.append(
            (
                "label",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                            ),
                        ),
                    ]
                ),
                binary_cats,
            )
        )
    if multi_cats:
        transformers.append(
            (
                "onehot",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                                min_frequency=RARE_LEVEL_MIN_FRACTION,
                            ),
                        ),
                    ]
                ),
                multi_cats,
            )
        )
    return Pipeline(
        [
            (
                "preprocessing",
                ColumnTransformer(transformers, remainder="drop"),
            )
        ]
    )


def run(input_path: Path, out_dir: Path) -> int:
    t0 = time.perf_counter()
    if not input_path.is_file():
        print(f"input not found: {input_path}")
        print("Run: uv run prepare_training_set.py   (or --full on HPC)")
        return 1

    print(f"Loading {input_path} …")
    df = pd.read_parquet(input_path)
    print(f"  raw shape: {df.shape}")

    if TARGET not in df.columns:
        print(f"missing target column '{TARGET}'")
        return 1

    df = df.dropna(subset=[TARGET]).drop_duplicates(keep="first")
    df[TARGET] = df[TARGET].astype(int)
    df = expand_datetime(df)

    keep = screen_columns(df, protected={TARGET})
    df = df[keep]
    print(f"  after screen/datetime: {df.shape}")

    y = df[TARGET]
    X = df.drop(columns=[TARGET])
    numeric, boolean, categorical = detect_feature_types(X, exclude=set())

    binary_cats, multi_cats, dropped_hi = [], [], []
    for col in categorical:
        nunique = X[col].nunique(dropna=True)
        if nunique <= 2:
            binary_cats.append(col)
        elif nunique <= MAX_ONEHOT_CARDINALITY:
            multi_cats.append(col)
        else:
            dropped_hi.append(col)
    if dropped_hi:
        X = X.drop(columns=dropped_hi)
        print(f"  dropped high-cardinality: {len(dropped_hi)}")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_SEED, stratify=y
    )
    X_validation, X_test, y_validation, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_SEED, stratify=y_temp
    )

    pipeline = build_pipeline(numeric, boolean, binary_cats, multi_cats)
    print("Fitting preprocessing pipeline on train only …")
    X_train_p = pipeline.fit_transform(X_train)
    X_val_p = pipeline.transform(X_validation)
    X_test_p = pipeline.transform(X_test)

    feature_names = list(pipeline.named_steps["preprocessing"].get_feature_names_out())
    X_train_df = pd.DataFrame(X_train_p, columns=feature_names, dtype=np.float32)
    X_val_df = pd.DataFrame(X_val_p, columns=feature_names, dtype=np.float32)
    X_test_df = pd.DataFrame(X_test_p, columns=feature_names, dtype=np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "X_train": X_train_df,
        "X_validation": X_val_df,
        "X_test": X_test_df,
        "y_train": y_train.reset_index(drop=True),
        "y_validation": y_validation.reset_index(drop=True),
        "y_test": y_test.reset_index(drop=True),
    }
    joblib.dump(bundle, out_dir / "preprocessed_data.joblib")
    joblib.dump(pipeline, out_dir / "preprocessing_pipeline.pkl")
    joblib.dump(feature_names, out_dir / "feature_names.pkl")
    joblib.dump(
        {
            "source_file": str(input_path),
            "target_column": TARGET,
            "problem_type": "Binary Classification",
            "random_seed": RANDOM_SEED,
            "raw_shape": list(df.shape),
            "n_output_features": len(feature_names),
            "split_sizes": {
                "train": len(X_train_df),
                "validation": len(X_val_df),
                "test": len(X_test_df),
            },
            "dropped_high_cardinality": dropped_hi,
        },
        out_dir / "preprocessing_metadata.pkl",
    )

    print(
        f"wrote bundle → {out_dir / 'preprocessed_data.joblib'}\n"
        f"  train/val/test = {len(X_train_df):,} / {len(X_val_df):,} / {len(X_test_df):,}\n"
        f"  features = {len(feature_names)}  ({time.perf_counter() - t0:.1f}s)"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    return run(args.input, args.out_dir)


if __name__ == "__main__":
    sys.exit(main())
