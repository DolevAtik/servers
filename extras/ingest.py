"""Convert daily drive-stats CSVs into Parquet and register them in a DuckDB warehouse.

Usage:
    uv run ingest.py            # convert any new/changed CSVs, then refresh the view
    uv run ingest.py --force    # re-convert everything
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent   # this script lives in extras/
DATA_DIR = ROOT / "data"
PARQUET_DIR = ROOT / "parquet"
WAREHOUSE = ROOT / "warehouse.duckdb"

# Identity columns are typed explicitly so every daily file lands on the same
# schema. cluster_id / pod_id / pod_slot_num keep their leading zeros as text.
FIXED_TYPES = {
    "date": "DATE",
    "serial_number": "VARCHAR",
    "model": "VARCHAR",
    "capacity_bytes": "BIGINT",
    "failure": "SMALLINT",
    "datacenter": "VARCHAR",
    "cluster_id": "VARCHAR",
    "vault_id": "VARCHAR",
    "pod_id": "VARCHAR",
    "pod_slot_num": "VARCHAR",
    "is_legacy_format": "BOOLEAN",
}


def column_types(csv_path: Path) -> dict[str, str]:
    """Pin a type for every column in the file, so schemas match across days.

    SMART columns come and go between years of data, so they are typed by name
    pattern rather than from a fixed list.
    """
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        header = next(csv.reader(fh))

    types: dict[str, str] = {}
    for col in header:
        if col in FIXED_TYPES:
            types[col] = FIXED_TYPES[col]
        elif col.endswith("_normalized"):
            types[col] = "INTEGER"
        elif col.endswith("_raw"):
            types[col] = "BIGINT"
        else:
            types[col] = "VARCHAR"
    return types


def needs_convert(csv_path: Path, parquet_path: Path, force: bool) -> bool:
    if force or not parquet_path.exists():
        return True
    return csv_path.stat().st_mtime > parquet_path.stat().st_mtime


def sql_str(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def convert(con: duckdb.DuckDBPyConnection, csv_path: Path, parquet_path: Path) -> int:
    # `columns` has to be a literal struct in the SQL text — DuckDB reads it at
    # bind time, so it cannot come through as a prepared parameter.
    types = column_types(csv_path)
    columns = ", ".join(f"{sql_str(col)}: {sql_str(typ)}" for col, typ in types.items())
    con.execute(
        f"""
        COPY (
            SELECT * FROM read_csv({sql_str(str(csv_path))},
                header = true, columns = {{{columns}}}, ignore_errors = false)
        )
        TO {sql_str(str(parquet_path))} (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    return con.execute(
        "SELECT count(*) FROM read_parquet(?)", [str(parquet_path)]
    ).fetchone()[0]


def refresh_view(con: duckdb.DuckDBPyConnection) -> None:
    """Point `drive_stats` at every Parquet file.

    union_by_name lets older and newer files with different SMART columns
    coexist — missing columns read back as NULL.
    """
    glob = str(PARQUET_DIR / "*.parquet")
    con.execute("DROP VIEW IF EXISTS drive_stats")
    con.execute(
        f"CREATE VIEW drive_stats AS SELECT * FROM read_parquet('{glob}', union_by_name = true)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-convert existing files")
    args = parser.parse_args()

    csv_files = sorted(DATA_DIR.glob("*.csv"))
    if not csv_files:
        print(f"no CSVs found in {DATA_DIR}")
        return 1

    PARQUET_DIR.mkdir(exist_ok=True)
    con = duckdb.connect(WAREHOUSE)

    converted = skipped = 0
    for csv_path in csv_files:
        parquet_path = PARQUET_DIR / f"{csv_path.stem}.parquet"
        if not needs_convert(csv_path, parquet_path, args.force):
            skipped += 1
            continue

        start = time.perf_counter()
        rows = convert(con, csv_path, parquet_path)
        mb_in = csv_path.stat().st_size / 1e6
        mb_out = parquet_path.stat().st_size / 1e6
        print(
            f"{csv_path.name}: {rows:,} rows  {mb_in:.0f}MB -> {mb_out:.0f}MB"
            f"  ({time.perf_counter() - start:.1f}s)"
        )
        converted += 1

    refresh_view(con)
    total, days = con.execute(
        "SELECT count(*), count(DISTINCT date) FROM drive_stats"
    ).fetchone()
    con.close()

    print(f"\nconverted {converted}, skipped {skipped} (up to date)")
    print(f"warehouse: {total:,} rows across {days} day(s) -> {WAREHOUSE.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
