"""
Reusable data cleaning for the SP-buy fraud project (PBI-03).

The same functions are used by:
  * notebooks/01_eda_data_cleaning.ipynb  (historical "base" data)
  * the ETL pipeline                       (new customers_XXX / orders_XXX / labels_XXX batches)

Every function takes a raw DataFrame (as read from the CSV) and returns a cleaned copy.
Nothing is hard-coded to the base files, so any new batch with the same schema works.

Usage
-----
    from src.cleaning import load_raw, clean_all
    raw = load_raw("data/raw", suffix="base")          # or suffix="XXX" / a URL batch
    customers, orders, labels = clean_all(*raw)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Expected schema (from CA1 spec, Appendix A1)
# ---------------------------------------------------------------------------
CUSTOMER_COLS = [
    "country_code", "customer_id", "mobile_verified",
    "num_orders_last_50days", "num_cancelled_orders_last_50days",
    "num_refund_orders_last_50days", "total_payment_last_50days",
    "num_associated_customers", "first_order_datetime",
]
ORDER_COLS = [
    "country_code", "order_id", "collect_type", "payment_method",
    "order_value", "num_items_ordered", "refund_value", "order_date",
]
LABEL_COLS = ["country_code", "order_id", "customer_id", "is_fraud"]

# IDs are hash strings: always read them as text so nothing is lost or converted.
_ID_DTYPES = {"customer_id": str, "order_id": str, "mobile_verified": str, "country_code": str}

VALID_COUNTRIES = {"MY", "PH", "PK", "TH", "BD"}

# Accepted date formats seen in orders.order_date
# e.g. "2023/04/09", "2023/May/06", "2023-03-09"
_ORDER_DATE_FORMATS = ["%Y/%m/%d", "%Y/%b/%d", "%Y-%m-%d"]

# Variants of the same payment method that differ only in spelling/case.
_PAYMENT_METHOD_MAP = {
    "payment on delivery": "payment on delivery",
    "on delivery": "payment on delivery",
    "online banking": "online banking",
}

_TRUE_VALUES = {"true", "yes", "y", "1", "t"}
_FALSE_VALUES = {"false", "no", "n", "0", "f"}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def read_csv(path_or_url: str | Path) -> pd.DataFrame:
    """Read one CSV (local path or public URL) with IDs kept as strings."""
    return pd.read_csv(path_or_url, dtype=_ID_DTYPES, low_memory=False)


def load_raw(folder: str | Path, suffix: str = "base") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load customers_<suffix>.csv, orders_<suffix>.csv and labels_<suffix>.csv from a folder."""
    folder = Path(folder)
    customers = read_csv(folder / f"customers_{suffix}.csv")
    orders = read_csv(folder / f"orders_{suffix}.csv")
    labels = read_csv(folder / f"labels_{suffix}.csv")
    return customers, orders, labels


def check_schema(df: pd.DataFrame, expected: list[str], name: str) -> None:
    """Raise a clear error if a batch is missing required columns."""
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing required columns {missing}")


# ---------------------------------------------------------------------------
# Small reusable helpers
# ---------------------------------------------------------------------------
def standardise_country(s: pd.Series) -> pd.Series:
    """'pk ' -> 'PK'. Country codes appear in both upper and lower case."""
    return s.astype("string").str.strip().str.upper()


def to_bool(s: pd.Series) -> pd.Series:
    """Map True/False/yes/no (any case) to a nullable boolean."""
    lowered = s.astype("string").str.strip().str.lower()
    out = pd.Series(pd.NA, index=s.index, dtype="boolean")
    out[lowered.isin(_TRUE_VALUES)] = True
    out[lowered.isin(_FALSE_VALUES)] = False
    return out


def parse_order_date(s: pd.Series) -> pd.Series:
    """Parse order dates written in several formats into datetime64."""
    s = s.astype("string").str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    for fmt in _ORDER_DATE_FORMATS:
        todo = out.isna() & s.notna()
        if not todo.any():
            break
        out[todo] = pd.to_datetime(s[todo], format=fmt, errors="coerce")
    return out


def drop_duplicate_keys(df: pd.DataFrame, keys: list[str], name: str) -> pd.DataFrame:
    """Remove exact duplicate rows, then keep the last row for any repeated key."""
    before = len(df)
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset=keys, keep="last")
    removed = before - len(df)
    if removed:
        log.info("%s: removed %d duplicate rows on %s", name, removed, keys)
    return df


# ---------------------------------------------------------------------------
# Table cleaners
# ---------------------------------------------------------------------------
def clean_customers(df: pd.DataFrame) -> pd.DataFrame:
    """Clean a customers table.

    Fixes
    -----
    * country_code: lower-case codes ('pk', 'my') -> upper case
    * mobile_verified: 'True' / 'False' / 'yes' -> boolean
    * count columns -> integers; negative values (none in base data) -> NaN
    * first_order_datetime -> datetime (missing values are kept as NaT, see features.py)
    * duplicate customer_id -> keep the last record
    """
    check_schema(df, CUSTOMER_COLS, "customers")
    df = df[CUSTOMER_COLS].copy()

    df["customer_id"] = df["customer_id"].astype("string").str.strip()
    df["country_code"] = standardise_country(df["country_code"])
    df["mobile_verified"] = to_bool(df["mobile_verified"])

    count_cols = [
        "num_orders_last_50days", "num_cancelled_orders_last_50days",
        "num_refund_orders_last_50days", "num_associated_customers",
    ]
    for col in count_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[df[col] < 0, col] = np.nan
        df[col] = df[col].round().astype("Int64")

    df["total_payment_last_50days"] = pd.to_numeric(df["total_payment_last_50days"], errors="coerce")
    df.loc[df["total_payment_last_50days"] < 0, "total_payment_last_50days"] = np.nan

    df["first_order_datetime"] = pd.to_datetime(df["first_order_datetime"], errors="coerce")

    df = df.dropna(subset=["customer_id"])
    df = drop_duplicate_keys(df, ["customer_id"], "customers")
    return df.reset_index(drop=True)


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Clean an orders table.

    Fixes
    -----
    * country_code -> upper case
    * collect_type: 'Delivery' / 'delivery' -> 'delivery'; 'pickup' kept
    * payment_method: lower-cased, spelling variants merged
      ('on Delivery', 'payment on Delivery' -> 'payment on delivery'),
      missing -> 'unknown' (missing is informative, so it is kept as its own category)
    * order_date: mixed formats ('2023/04/09', '2023/May/06', '2023-03-09') -> datetime
    * num_items_ordered: stored as 4.0 -> integer; missing -> median
    * numeric columns: negative values -> NaN
    * duplicate (country_code, order_id) -> keep the last record.
      NOTE: order_id alone is NOT unique - the same ID appears in two countries,
      so the key is (country_code, order_id).
    """
    check_schema(df, ORDER_COLS, "orders")
    df = df[ORDER_COLS].copy()

    df["order_id"] = df["order_id"].astype("string").str.strip()
    df["country_code"] = standardise_country(df["country_code"])

    df["collect_type"] = df["collect_type"].astype("string").str.strip().str.lower()

    pm = df["payment_method"].astype("string").str.strip().str.lower()
    df["payment_method"] = pm.replace(_PAYMENT_METHOD_MAP).fillna("unknown")

    for col in ["order_value", "refund_value", "num_items_ordered"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[df[col] < 0, col] = np.nan

    median_items = df["num_items_ordered"].median()
    df["num_items_ordered"] = df["num_items_ordered"].fillna(median_items).round().astype("Int64")

    df["order_date"] = parse_order_date(df["order_date"])

    df = df.dropna(subset=["order_id"])
    df = drop_duplicate_keys(df, ["country_code", "order_id"], "orders")
    return df.reset_index(drop=True)


def clean_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Clean a labels table.

    Fixes
    -----
    * country_code -> upper case ('ph', 'my' -> 'PH', 'MY')
    * is_fraud -> integer 0/1; rows with an invalid label are dropped
    * duplicate (country_code, order_id) -> keep the last record
    """
    check_schema(df, LABEL_COLS, "labels")
    df = df[LABEL_COLS].copy()

    df["order_id"] = df["order_id"].astype("string").str.strip()
    df["customer_id"] = df["customer_id"].astype("string").str.strip()
    df["country_code"] = standardise_country(df["country_code"])

    df["is_fraud"] = pd.to_numeric(df["is_fraud"], errors="coerce")
    df = df[df["is_fraud"].isin([0, 1])].copy()
    df["is_fraud"] = df["is_fraud"].astype("int8")

    df = df.dropna(subset=["order_id", "customer_id"])
    df = drop_duplicate_keys(df, ["country_code", "order_id"], "labels")
    return df.reset_index(drop=True)


def clean_all(customers: pd.DataFrame, orders: pd.DataFrame, labels: pd.DataFrame):
    """Clean all three tables of one batch. Returns (customers, orders, labels)."""
    return clean_customers(customers), clean_orders(orders), clean_labels(labels)


# ---------------------------------------------------------------------------
# Quality report (used in the notebook and by the ETL logs)
# ---------------------------------------------------------------------------
def quality_report(df: pd.DataFrame, keys: list[str] | None = None) -> pd.DataFrame:
    """One row per column: dtype, missing count/% and number of unique values."""
    report = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "missing_%": (df.isna().mean() * 100).round(3),
        "unique": df.nunique(dropna=True),
    })
    if keys:
        report.attrs["duplicate_keys"] = int(df.duplicated(subset=keys).sum())
    return report
