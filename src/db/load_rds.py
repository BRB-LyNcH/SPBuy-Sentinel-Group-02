"""
Load the SP-buy tables into the team's RDS MySQL database (idempotent upsert: safe to re-run,
and safe for new batches - existing keys are updated, new keys are inserted).

Run from the repo root (same style as src/models/zin_models.py):

    python -m src.db.load_rds                                  # data/processed/*_clean.csv  -> RDS
    python -m src.db.load_rds --source raw --suffix etl_01     # data/raw/*_etl_01.csv, cleaned with
                                                               # src.cleaning.clean_all first
    python -m src.db.load_rds --dry-run                        # validate against the schema, no DB needed

From the ETL pipeline (PBI-20), after cleaning:

    from src.cleaning import clean_all, load_raw
    from src.db.load_rds import load_tables
    load_tables(*clean_all(*load_raw(data_dir, suffix=suffix)), batch_tag=suffix)

Tables are created by src/db/schema.sql (run it once); src/db/verify.sql checks the result.

Configuration (never hard-coded) - environment variables, or a .env file in the repo root:
    DB_HOST   DB_PORT (default 3306)   DB_NAME (default ca1)
    DB_USER   DB_PASSWORD   (if unset, taken from MLFLOW_BACKEND_STORE_URI - same RDS server)
    DATA_DIR  folder for --source raw (default data/raw)

Requires: pandas, sqlalchemy, pymysql
"""
from __future__ import annotations

import argparse
import os
import time
from urllib.parse import unquote, urlsplit

import pandas as pd

CHUNK = 10_000
ID_DTYPES = {"customer_id": str, "order_id": str, "country_code": str}  # hash IDs stay text

# Where the team keeps each stage (see folder structure)
PROCESSED_DIR, PROCESSED_SUFFIX = "data/processed", "clean"
RAW_DIR, RAW_SUFFIX = "data/raw", "base"

# column -> max length of the VARCHAR/CHAR columns in schema.sql (checked before loading)
MAXLEN = {"customer_id": 16, "order_id": 16, "country_code": 2, "collect_type": 16, "payment_method": 32}

TABLES = {  # table -> (columns in order, primary key)
    "customers": (["customer_id", "country_code", "mobile_verified", "num_orders_last_50days",
                   "num_cancelled_orders_last_50days", "num_refund_orders_last_50days",
                   "total_payment_last_50days", "num_associated_customers", "first_order_datetime"],
                  ["customer_id"]),
    "orders": (["country_code", "order_id", "collect_type", "payment_method", "order_value",
                "num_items_ordered", "refund_value", "order_date"],
               ["country_code", "order_id"]),
    "labels": (["country_code", "order_id", "customer_id", "is_fraud"],
               ["country_code", "order_id"]),
}


REQUIRED = {  # columns that are NOT NULL in schema.sql; rows missing them cannot be loaded
    "customers": ["customer_id", "country_code"],
    "orders": ["country_code", "order_id"],
    "labels": ["country_code", "order_id", "customer_id", "is_fraud"],
}


def _credentials() -> tuple[str, str]:
    """DB_USER / DB_PASSWORD, or - if unset - the login already stored in MLFLOW_BACKEND_STORE_URI
    (the MLflow backend lives on the same RDS server, so it is the same account)."""
    user, password = os.getenv("DB_USER"), os.getenv("DB_PASSWORD")
    uri = os.getenv("MLFLOW_BACKEND_STORE_URI")
    if uri and not (user and password):
        parts = urlsplit(uri)
        user = user or unquote(parts.username or "")
        password = password or unquote(parts.password or "")
    if not (user and password):
        raise SystemExit("Set DB_USER and DB_PASSWORD (or MLFLOW_BACKEND_STORE_URI) in .env")
    return user, password


def get_engine():
    from sqlalchemy import create_engine
    from sqlalchemy.engine import URL
    try:  # optional: read DB_* from the .env file in the repo root
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    if not os.getenv("DB_HOST"):
        raise SystemExit("Missing environment variable: DB_HOST")
    user, password = _credentials()
    url = URL.create("mysql+pymysql", username=user, password=password, host=os.environ["DB_HOST"],
                     port=int(os.getenv("DB_PORT", "3306")), database=os.getenv("DB_NAME", "ca1"))
    return create_engine(url, pool_pre_ping=True, connect_args={"connect_timeout": 15})


def prepare(name: str, df: pd.DataFrame, batch_tag: str) -> pd.DataFrame:
    """Select/typecast columns to match the table and fail early on anything the schema would reject."""
    cols, pk = TABLES[name]
    absent = [c for c in cols if c not in df.columns]
    if absent:
        raise ValueError(f"{name}: missing columns {absent}")
    out = df[cols].copy()
    bad = out[REQUIRED[name]].isna().any(axis=1)
    if bad.any():
        print(f"  ! {name}: dropping {int(bad.sum())} rows with a missing key/required value")
        out = out[~bad].copy()
    if "mobile_verified" in out:  # clean_customers gives a nullable boolean (NA = unknown)
        out["mobile_verified"] = out["mobile_verified"].astype("Int64")
    if "first_order_datetime" in out:
        out["first_order_datetime"] = pd.to_datetime(out["first_order_datetime"], errors="coerce")
    if "order_date" in out:
        out["order_date"] = pd.to_datetime(out["order_date"], errors="coerce").dt.date
    if "is_fraud" in out:
        out["is_fraud"] = out["is_fraud"].astype("int64")
    dups = int(out.duplicated(pk).sum())
    if dups:  # would silently overwrite each other in an upsert - keep the last, say so
        print(f"  ! {name}: {dups} duplicate primary keys in input, keeping the last")
        out = out.drop_duplicates(pk, keep="last")
    for col, n in MAXLEN.items():
        if col in out and out[col].astype(str).str.len().max() > n:
            raise ValueError(f"{name}.{col} longer than {n} chars - widen the column in schema.sql")
    out["batch_tag"] = batch_tag
    return out


def _records(df: pd.DataFrame):
    """NaN/NaT -> None so MySQL gets NULL."""
    return df.astype(object).where(df.notna(), None).to_dict("records")  # python scalars, pymysql-safe


def upsert(engine, name: str, df: pd.DataFrame) -> int:
    from sqlalchemy import MetaData, Table
    from sqlalchemy.dialects.mysql import insert
    table = Table(name, MetaData(), autoload_with=engine)
    pk = set(TABLES[name][1])
    n = 0
    for start in range(0, len(df), CHUNK):
        rows = _records(df.iloc[start:start + CHUNK])
        stmt = insert(table).values(rows)
        stmt = stmt.on_duplicate_key_update({c: stmt.inserted[c] for c in df.columns if c not in pk})
        with engine.begin() as conn:  # one transaction per chunk
            conn.execute(stmt)
        n += len(rows)
        print(f"  {name}: {n:,}/{len(df):,}", end="\r", flush=True)
    print()
    return n


def load_tables(customers, orders, labels, batch_tag: str = "base", engine=None, dry_run: bool = False) -> dict:
    """Upsert the three CLEANED tables (same order as src.cleaning.clean_all returns them)."""
    t0 = time.time()
    frames = {n: prepare(n, d, batch_tag) for n, d in
              (("customers", customers), ("orders", orders), ("labels", labels))}
    counts = {n: len(f) for n, f in frames.items()}
    if dry_run:
        print("dry-run OK:", counts)
        return counts
    engine = engine or get_engine()
    for name, frame in frames.items():
        print(f"Loading {name} ({len(frame):,} rows)")
        upsert(engine, name, frame)
    from sqlalchemy import text
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO etl_batches (batch_tag, customers_rows, orders_rows, labels_rows) "
                          "VALUES (:b, :c, :o, :l)"),
                     {"b": batch_tag, "c": counts["customers"], "o": counts["orders"], "l": counts["labels"]})
    print(f"Done in {time.time() - t0:.0f}s")
    return counts


def read_frames(source: str, data_dir: str, suffix: str):
    """processed: already-cleaned CSVs.  raw: load_raw + clean_all from src/cleaning.py."""
    if source == "raw":
        from src.cleaning import clean_all, load_raw
        return clean_all(*load_raw(data_dir, suffix=suffix))
    read = lambda n: pd.read_csv(os.path.join(data_dir, f"{n}_{suffix}.csv"), dtype=ID_DTYPES)
    return read("customers"), read("orders"), read("labels")


def main() -> None:
    p = argparse.ArgumentParser(description="Load SP-buy tables into RDS MySQL")
    p.add_argument("--source", choices=["processed", "raw"], default="processed",
                   help="processed: cleaned CSVs in data/processed; raw: clean data/raw first")
    p.add_argument("--data-dir", default=None,
                   help=f"default: {PROCESSED_DIR} (processed) or $DATA_DIR / {RAW_DIR} (raw)")
    p.add_argument("--suffix", default=None,
                   help=f"customers_<suffix>.csv etc. default: {PROCESSED_SUFFIX} (processed) or {RAW_SUFFIX} (raw)")
    p.add_argument("--batch-tag", default="base", help="label stored in batch_tag / etl_batches")
    p.add_argument("--dry-run", action="store_true", help="validate only, do not touch the database")
    a = p.parse_args()

    raw = a.source == "raw"
    data_dir = a.data_dir or (os.getenv("DATA_DIR", RAW_DIR) if raw else PROCESSED_DIR)
    suffix = a.suffix or (RAW_SUFFIX if raw else PROCESSED_SUFFIX)
    customers, orders, labels = read_frames(a.source, data_dir, suffix)
    load_tables(customers, orders, labels, a.batch_tag, dry_run=a.dry_run)


if __name__ == "__main__":
    main()
