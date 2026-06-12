"""Validate the document_chunks table with Great Expectations.

Loads the table into pandas, wraps it in a PandasDataset, and runs the
suite defined in expectations/document_suite.json.

Usage:
    python scripts/validate_documents.py [--verbose]

Exit code 0 = all expectations passed, 1 = at least one failed.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
import psycopg2
from dotenv import load_dotenv
from great_expectations.dataset import PandasDataset

load_dotenv()

SUITE_PATH = Path(__file__).parent.parent / "expectations" / "document_suite.json"
EXPECTED_COLUMNS = {
    "id", "run_id", "object_name", "chunk_index",
    "char_start", "chunk_text", "chroma_id", "created_at",
}


def load_chunks(dsn: str) -> pd.DataFrame | None:
    conn = psycopg2.connect(dsn)
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('public.document_chunks')")
            if cur.fetchone()[0] is None:
                return None
        return pd.read_sql("SELECT * FROM document_chunks", conn)
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run GE validation on document_chunks")
    parser.add_argument("--verbose", action="store_true", help="print full results")
    args = parser.parse_args()

    dsn = os.getenv("POSTGRES_DSN", "postgresql://raguser:ragpass@localhost:5450/ragdb")
    df = load_chunks(dsn)

    # expect_table_to_exist has no pandas equivalent; checked manually
    if df is None:
        print("FAIL  expect_table_to_exist: document_chunks does not exist")
        return 1
    print("PASS  expect_table_to_exist")

    if df.empty:
        print("WARN  table exists but is empty, ingest documents first")
        return 1

    suite = json.loads(SUITE_PATH.read_text())
    dataset = PandasDataset(df)

    failures = 0
    for exp in suite["expectations"]:
        name = exp["expectation_type"]
        kwargs = exp.get("kwargs", {})
        if name == "expect_table_to_exist":
            continue  # handled above
        method = getattr(dataset, name, None)
        if method is None:
            print(f"SKIP  {name}: not supported by PandasDataset")
            continue
        result = method(**kwargs)
        label = kwargs.get("column", kwargs.get("column_set", ""))
        if result.success:
            print(f"PASS  {name} {label}")
        else:
            failures += 1
            print(f"FAIL  {name} {label}")
            if args.verbose:
                print(json.dumps(result.to_json_dict()["result"], indent=2, default=str))

    print(f"\n{len(df)} rows checked, {failures} expectation(s) failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
