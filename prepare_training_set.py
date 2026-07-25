"""Build a training Parquet table from daily drive-stats CSVs.

Laptop (default): all failures + a healthy sample.
HPC / full: every row from every day (needs lots of disk + RAM later).

Usage:
    uv run prepare_training_set.py
    uv run prepare_training_set.py --healthy 200000
    uv run prepare_training_set.py --full
    uv run prepare_training_set.py --full --out data/training_full.parquet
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


def build(
    *,
    src_dir: Path,
    out_parquet: Path,
    part_dir: Path,
    healthy_target: int | None,
    full: bool,
) -> int:
    files = sorted(src_dir.glob("*.csv"))
    if not files:
        print(f"no CSVs in {src_dir}")
        return 1

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    part_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    parts: list[Path] = []
    n_fail = n_healthy = 0
    t0 = time.perf_counter()

    if full:
        print(f"FULL mode — converting {len(files)} daily CSVs (no sampling)")
    else:
        assert healthy_target is not None
        per_day = max(1, healthy_target // len(files))
        print(
            f"REDUCED mode — all failures + ~{per_day} healthy/day "
            f"(target healthy={healthy_target:,})"
        )

    for i, csv_path in enumerate(files, start=1):
        part = part_dir / f"{csv_path.stem}.parquet"
        if full:
            con.execute(
                f"""
                COPY (
                    SELECT * FROM read_csv_auto(?, header = true)
                )
                TO '{part.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """,
                [str(csv_path)],
            )
        else:
            per_day = max(1, healthy_target // len(files))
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

    glob = (part_dir / "*.parquet").as_posix()
    con.execute(
        f"""
        COPY (SELECT * FROM read_parquet('{glob}', union_by_name = true))
        TO '{out_parquet.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )

    wh = duckdb.connect(WAREHOUSE)
    wh.execute("DROP VIEW IF EXISTS drive_stats")
    wh.execute(
        f"CREATE VIEW drive_stats AS SELECT * FROM read_parquet('{out_parquet.as_posix()}')"
    )
    total, days, fails = wh.execute(
        "SELECT count(*), count(DISTINCT date), sum(failure)::BIGINT FROM drive_stats"
    ).fetchone()
    wh.close()
    con.close()

    mb = out_parquet.stat().st_size / 1e6
    print(
        f"\nwrote {out_parquet}  ({mb:.1f} MB)\n"
        f"rows={total:,}  days={days}  failures={fails:,}  "
        f"healthy={total - fails:,}  ({time.perf_counter() - t0:.0f}s)"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src",
        type=Path,
        default=SRC_DIR,
        help="folder of daily CSVs (default: data_Q1_2026)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output parquet path (default: data/training_reduced.parquet "
        "or data/training_full.parquet with --full)",
    )
    parser.add_argument(
        "--parts",
        type=Path,
        default=None,
        help="directory for per-day parquet parts",
    )
    parser.add_argument(
        "--healthy",
        type=int,
        default=50_000,
        help="target healthy rows when not using --full (default: 50000)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="keep every row (HPC). Needs ~12GB+ disk and lots of RAM later.",
    )
    args = parser.parse_args()

    out = args.out
    if out is None:
        out = OUT_DIR / ("training_full.parquet" if args.full else "training_reduced.parquet")
    parts = args.parts
    if parts is None:
        parts = ROOT / "parquet" / ("_full_parts" if args.full else "_reduced_parts")

    return build(
        src_dir=args.src,
        out_parquet=out,
        part_dir=parts,
        healthy_target=None if args.full else args.healthy,
        full=args.full,
    )


if __name__ == "__main__":
    sys.exit(main())
