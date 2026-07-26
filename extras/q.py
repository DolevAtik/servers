"""Run SQL against the drive-stats warehouse.

Usage (from the project root):
    uv run extras/q.py "SELECT model, count(*) FROM drive_stats GROUP BY 1 ORDER BY 2 DESC"
    uv run extras/q.py --file report.sql
    uv run extras/q.py            # interactive prompt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent   # this script lives in extras/
WAREHOUSE = ROOT / "warehouse.duckdb"


def run(con: duckdb.DuckDBPyConnection, sql: str) -> None:
    con.execute(sql)
    print(con.sql(sql))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sql", nargs="?", help="SQL to run")
    parser.add_argument("--file", type=Path, help="read SQL from a file")
    args = parser.parse_args()

    if not WAREHOUSE.exists():
        print("no warehouse yet — run: uv run ingest.py")
        return 1

    con = duckdb.connect(WAREHOUSE, read_only=True)

    if args.file:
        run(con, args.file.read_text(encoding="utf-8"))
    elif args.sql:
        run(con, args.sql)
    else:
        print("drive_stats warehouse — blank line or Ctrl-C to quit")
        while True:
            try:
                sql = input("sql> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not sql:
                break
            try:
                run(con, sql)
            except duckdb.Error as exc:
                print(f"error: {exc}")

    con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
