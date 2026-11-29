"""
PBI-18 - Automate cleaning and transformation of incoming data.

One function, transform_batch(), turns ANY raw batch (base data or a new customers_XXX /
orders_XXX / labels_XXX batch) into clean tables + the modelling table, using exactly the
same code as the historical data:

    raw tables --clean_all()--> clean customers / orders / labels   (src/cleaning.py, PBI-03)
               --build_model_table()--> one row per labelled order    (src/features.py, PBI-04)
               --validate()--> stop the pipeline if the batch is broken

Where it sits in the ETL:

    PBI-17 retrieve CSVs  ->  PBI-18 transform_batch()  ->  PBI-19 load_tables() into RDS
                                                         ->  PBI-20 retrain BEST_VERSIONs

    from src.cleaning import load_raw
    from src.etl.transform import transform_batch
    result = transform_batch(*load_raw("data/raw", suffix="test"), batch_tag="test")
    result.customers, result.orders, result.labels   # -> src.db.load_rds.load_tables(...)
    result.table                                      # -> train_and_log(...)

Run on its own from the repo root (no database or MLflow needed):

    python -m src.etl.transform                         # data/raw/*_base.csv
    python -m src.etl.transform --suffix test            # data/raw/*_test.csv
    python -m src.etl.transform --suffix test --save     # also write data/processed/*_test_clean.csv
    python -m src.db.load_rds --suffix test_clean --batch-tag test   # load those files (ALWAYS pass --batch-tag)

Validation rules
----------------
Errors stop the pipeline, because loading a broken batch would corrupt RDS or the models:
  * a table is empty after cleaning
  * duplicate keys: customers.customer_id, orders/labels (country_code, order_id)
  * is_fraud not 0/1
  * modelling table missing a feature column, or contains the leaky refund_value as a feature
Warnings are logged and the pipeline continues (new data can legitimately differ a little):
  * rows with a missing key (customer_id / country_code / order_id) are DROPPED and counted - one bad row
    must not stop a whole batch, and src.db.load_rds drops such rows too (it cannot store a NULL key)
  * rows dropped for a missing key or a country_code longer than 2 characters (counted per table)
  * unknown country codes, unparsed order dates
  * labels whose order is missing (dropped by the inner join), customers missing for labels
  * fraud rate outside 1-50% (base data is ~11%)
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.cleaning import VALID_COUNTRIES, clean_all, load_raw
from src.features import FEATURES, LEAKY_COLUMNS, TARGET, build_model_table

log = logging.getLogger(__name__)

KEYS = {
    "customers": ["customer_id"],               # matches src/db/schema.sql primary keys
    "orders": ["country_code", "order_id"],     # order_id alone repeats across countries
    "labels": ["country_code", "order_id"],
}
REQUIRED = {  # columns that are NOT NULL in src/db/schema.sql; a row without them cannot be loaded
    "customers": ["customer_id", "country_code"],
    "orders": ["country_code", "order_id"],
    "labels": ["country_code", "order_id", "customer_id"],
}
FRAUD_RATE_RANGE = (0.01, 0.50)   # outside this range -> warning (base data: ~11%)


class BatchValidationError(ValueError):
    """Raised when a batch is too broken to load into RDS or train on."""


@dataclass
class TransformResult:
    """Everything the next ETL steps need from one batch."""
    batch_tag: str
    customers: pd.DataFrame            # clean -> PBI-19 load_tables()
    orders: pd.DataFrame
    labels: pd.DataFrame
    table: pd.DataFrame                # modelling table -> PBI-20 train_and_log()
    report: dict = field(default_factory=dict)   # row counts, warnings, timing (for logs)


def drop_missing_keys(df: pd.DataFrame, name: str) -> tuple[pd.DataFrame, int]:
    """Drop rows that lack a required key column (src/cleaning.py only drops missing IDs). Returns (df, n_dropped)."""
    bad = df[REQUIRED[name]].isna().any(axis=1)
    n = int(bad.sum())
    return (df[~bad].reset_index(drop=True) if n else df), n


def drop_long_country_codes(df: pd.DataFrame, name: str) -> tuple[pd.DataFrame, int]:
    """Drop rows whose country_code is longer than 2 characters (the RDS column is CHAR(2): it cannot be stored).

    Valid codes are exactly 2 letters, so e.g. 'MYS' or 'Malaysia' is a bad record, not something to truncate.
    Missing codes are handled by drop_missing_keys(). Returns (df, n_dropped).
    """
    too_long = df["country_code"].notna() & (df["country_code"].astype(str).str.len() > 2)
    n = int(too_long.sum())
    return (df[~too_long].reset_index(drop=True) if n else df), n


def _check_keys(df: pd.DataFrame, name: str, errors: list[str]) -> None:
    # Missing keys are removed by drop_missing_keys() before validation, so this is only a safety net.
    keys = KEYS[name]
    missing = int(df[keys].isna().any(axis=1).sum())
    dups = int(df.duplicated(subset=keys).sum())
    if missing:
        errors.append(f"{name}: {missing} rows with a missing key {keys}")
    if dups:
        errors.append(f"{name}: {dups} duplicate keys {keys}")


def validate(customers: pd.DataFrame, orders: pd.DataFrame, labels: pd.DataFrame,
             table: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) for one cleaned batch. Errors mean: do not load."""
    errors: list[str] = []
    warnings: list[str] = []

    for name, df in (("customers", customers), ("orders", orders), ("labels", labels)):
        if df.empty:
            errors.append(f"{name}: no rows left after cleaning")
            continue
        _check_keys(df, name, errors)
        bad_country = ~df["country_code"].isin(VALID_COUNTRIES)
        if bad_country.any():
            found = sorted(df.loc[bad_country, "country_code"].dropna().astype(str).unique())
            warnings.append(f"{name}: {int(bad_country.sum())} rows with unknown country_code {found}")

    if not labels.empty and not labels["is_fraud"].isin([0, 1]).all():
        errors.append("labels: is_fraud contains values other than 0/1")

    if not orders.empty:
        unparsed = int(orders["order_date"].isna().sum())
        if unparsed:
            warnings.append(f"orders: {unparsed} order_date values could not be parsed")

    # Join coverage: how much of the batch actually reaches the modelling table
    if not labels.empty and not orders.empty:
        order_keys = orders.set_index(KEYS["orders"]).index
        no_order = int((~labels.set_index(KEYS["labels"]).index.isin(order_keys)).sum())
        if no_order:
            warnings.append(f"labels: {no_order} labels have no matching order (dropped by the join)")
    if not labels.empty and not customers.empty:
        no_customer = int((~labels["customer_id"].isin(customers["customer_id"])).sum())
        if no_customer:
            warnings.append(f"labels: {no_customer} labels have no customer record "
                            "(customer features imputed with the median)")

    # Modelling table: what the models will actually see
    if table.empty:
        errors.append("modelling table is empty (no labelled orders after the join)")
    else:
        absent = [c for c in FEATURES + [TARGET] if c not in table.columns]
        if absent:
            errors.append(f"modelling table missing columns {absent}")
        leaky = [c for c in LEAKY_COLUMNS if c in FEATURES]
        if leaky:
            errors.append(f"leaky columns used as features: {leaky}")
        rate = float(table[TARGET].mean())
        lo, hi = FRAUD_RATE_RANGE
        if not lo <= rate <= hi:
            warnings.append(f"fraud rate {rate:.1%} is outside the expected {lo:.0%}-{hi:.0%}")

    return errors, warnings


def transform_batch(customers_raw: pd.DataFrame, orders_raw: pd.DataFrame, labels_raw: pd.DataFrame,
                    batch_tag: str = "base", strict: bool = True) -> TransformResult:
    """Clean + transform one raw batch with the team's shared code, then validate it.

    strict=True raises BatchValidationError on errors (use in the ETL so a broken batch never
    reaches RDS or the models); strict=False only reports them (use for exploring a batch).
    """
    t0 = time.time()
    raw_rows = {"customers": len(customers_raw), "orders": len(orders_raw), "labels": len(labels_raw)}

    customers, orders, labels = clean_all(customers_raw, orders_raw, labels_raw)   # PBI-03 cleaning
    customers, n_c = drop_missing_keys(customers, "customers")
    orders, n_o = drop_missing_keys(orders, "orders")
    labels, n_l = drop_missing_keys(labels, "labels")
    dropped = {"customers": n_c, "orders": n_o, "labels": n_l}
    customers, c_c = drop_long_country_codes(customers, "customers")
    orders, c_o = drop_long_country_codes(orders, "orders")
    labels, c_l = drop_long_country_codes(labels, "labels")
    dropped_country = {"customers": c_c, "orders": c_o, "labels": c_l}
    table = build_model_table(customers, orders, labels)                          # PBI-04 features

    errors, warnings = validate(customers, orders, labels, table)
    warnings = [f"{name}: {n} rows dropped because a required key {REQUIRED[name]} was missing"
                for name, n in dropped.items() if n] + warnings
    warnings = [f"{name}: {n} rows dropped because country_code is longer than 2 characters"
                for name, n in dropped_country.items() if n] + warnings
    report = {
        "batch_tag": batch_tag,
        "raw_rows": raw_rows,
        "clean_rows": {"customers": len(customers), "orders": len(orders), "labels": len(labels)},
        "removed_rows": {k: raw_rows[k] - n for k, n in
                         (("customers", len(customers)), ("orders", len(orders)), ("labels", len(labels)))},
        "dropped_missing_key": dropped,
        "dropped_invalid_country": dropped_country,
        "model_rows": len(table),
        "fraud_rate": float(table[TARGET].mean()) if len(table) else None,
        "warnings": warnings,
        "errors": errors,
        "seconds": round(time.time() - t0, 1),
    }

    for w in warnings:
        log.warning("[%s] %s", batch_tag, w)
    if errors:
        for e in errors:
            log.error("[%s] %s", batch_tag, e)
        if strict:
            raise BatchValidationError(f"batch '{batch_tag}' failed validation: " + "; ".join(errors))

    log.info("[%s] transformed: %s clean rows -> %d modelling rows (fraud %.1f%%) in %.1fs",
             batch_tag, report["clean_rows"], len(table),
             100 * (report["fraud_rate"] or 0), report["seconds"])
    return TransformResult(batch_tag, customers, orders, labels, table, report)


def save_clean(result: TransformResult, out_dir: str | Path = "data/processed") -> list[Path]:
    """Write the clean tables as <table>_<batch_tag>_clean.csv (gitignored data/processed/).

    Load them later with: python -m src.db.load_rds --suffix <batch_tag>_clean --batch-tag <batch_tag>
    (without --batch-tag the rows would be stored under the default tag "base").
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in ("customers", "orders", "labels"):
        path = out / f"{name}_{result.batch_tag}_clean.csv"
        getattr(result, name).to_csv(path, index=False)
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="PBI-18: clean + transform one batch and validate it.")
    parser.add_argument("--data-dir", default="data/raw", help="folder with customers_<suffix>.csv etc.")
    parser.add_argument("--suffix", default="base", help="batch suffix, e.g. base or test")
    parser.add_argument("--save", action="store_true", help="write data/processed/<table>_<suffix>_clean.csv")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = transform_batch(*load_raw(args.data_dir, suffix=args.suffix), batch_tag=args.suffix)

    r = result.report
    print(f"\nBatch '{args.suffix}' OK in {r['seconds']}s")
    print(pd.DataFrame({"raw": r["raw_rows"], "clean": r["clean_rows"], "removed": r["removed_rows"]}).to_string())
    print(f"modelling table: {r['model_rows']:,} rows, fraud rate {r['fraud_rate']:.2%}, "
          f"{len(r['warnings'])} warning(s)")
    if args.save:
        for p in save_clean(result):
            print("saved", p)
        print(f"load into RDS with: python -m src.db.load_rds --suffix {args.suffix}_clean --batch-tag {args.suffix}")


if __name__ == "__main__":
    main()
