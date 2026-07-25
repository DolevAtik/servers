"""Build a reduced training table for failure prediction.

Keeps every failure row from Q1 and a stratified-by-day sample of healthy
drives, so Notebooks 03/05 can train without loading ~30M rows.

Usage:
    uv run prepare_training_set.py
    uv run prepare_training_set.py --healthy 40000
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).parent
SRC_DIR = ROOT / "data_Q1_2026"
OUT_DIR = ROOT / "data"
OUT_PARQUET = OUT_DIR / "training_reduced.parquet"
PART_DIR = ROOT / "parquet" / "_reduced_parts"
WAREHOUSE = ROOT / "warehouse.duckdb"


def build(healthy_target: int) -> int:
    files = sorted(SRC_DIR.glob("*.csv"))
    if not files:
        print(f"no CSVs in {SRC_DIR}")
        return 1

    OUT_DIR.mkdir(exist_ok=True)
    PART_DIR.mkdir(parents=True, exist_ok=True)

    per_day = max(1, healthy_target // len(files))
    con = duckdb.connect()

    parts: list[Path] = []
    n_fail = n_healthy = 0
    t0 = time.perf_counter()

    for i, csv_path in enumerate(files, start=1):
        part = PART_DIR / f"{csv_path.stem}.parquet"
        # All failures + a fixed healthy sample from this day.
        con.execute(
            f"""
            COPY (
                SELECT * FROM read_csv_auto(?, header = true)
                WHERE failure = 1
                UNION ALL BY NAME
                SELECT * FROM (
                    SELECT * FROM read_csv_auto(?, header = true)
                    WHERE failure = 0
                    USING SAMPLE {per_day}
                )
            )
            TO '{part.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """,
            [str(csv_path), str(csv_path)],
        )
        fail, healthy = con.execute(
            """
            SELECT
                coalesce(sum(CASE WHEN failure = 1 THEN 1 ELSE 0 END), 0)::BIGINT,
                coalesce(sum(CASE WHEN failure = 0 THEN 1 ELSE 0 END), 0)::BIGINT
            FROM read_parquet(?)
            """,
            [str(part)],
        ).fetchone()
        n_fail += fail
        n_healthy += healthy
        parts.append(part)
        if i % 10 == 0 or i == len(files):
            print(
                f"  [{i}/{len(files)}] failures={n_fail:,}  healthy={n_healthy:,}"
                f"  ({time.perf_counter() - t0:.0f}s)"
            )

    glob = (PART_DIR / "*.parquet").as_posix()
    con.execute(
        f"""
        COPY (SELECT * FROM read_parquet('{glob}', union_by_name = true))
        TO '{OUT_PARQUET.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    # Point the warehouse at the reduced table so NB01-style loaders work too.
    wh = duckdb.connect(WAREHOUSE)
    wh.execute("DROP VIEW IF EXISTS drive_stats")
    wh.execute(
        f"CREATE VIEW drive_stats AS SELECT * FROM read_parquet('{OUT_PARQUET.as_posix()}')"
    )
    total, days, fails = wh.execute(
        "SELECT count(*), count(DISTINCT date), sum(failure)::BIGINT FROM drive_stats"
    ).fetchone()
    wh.close()
    con.close()

    mb = OUT_PARQUET.stat().st_size / 1e6
    print(
        f"\nwrote {OUT_PARQUET.relative_to(ROOT)}  ({mb:.1f} MB)\n"
        f"rows={total:,}  days={days}  failures={fails:,}  "
        f"healthy={total - fails:,}  ({time.perf_counter() - t0:.0f}s)"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--healthy",
        type=int,
        default=50_000,
        help="target number of healthy rows to sample (default: 50000)",
    )
    args = parser.parse_args()
    return build(args.healthy)


if __name__ == "__main__":
    sys.exit(main())
