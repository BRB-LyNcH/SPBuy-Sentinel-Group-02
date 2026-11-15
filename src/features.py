"""
Feature engineering for the SP-buy fraud project (PBI-04).

Builds ONE row per labelled order by joining the three cleaned tables, then adds
customer-behaviour features. Every team member should train on this same table so
models can be compared fairly (README: "keep shared feature engineering consistent").

Usage
-----
    from src.cleaning import load_raw, clean_all
    from src.features import build_model_table, FEATURES, TARGET, make_preprocessor

    customers, orders, labels = clean_all(*load_raw("data/raw"))
    table = build_model_table(customers, orders, labels)
    X, y = table[FEATURES], table[TARGET]

    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LogisticRegression
    model = Pipeline([("prep", make_preprocessor()), ("clf", LogisticRegression(max_iter=1000))])
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "is_fraud"
ID_COLS = ["order_id", "customer_id", "order_date"]  # country_code is also a feature (below)

# --- numeric features ------------------------------------------------------
RAW_NUMERIC = [
    "order_value",
    "num_items_ordered",
    "num_orders_last_50days",
    "num_cancelled_orders_last_50days",
    "num_refund_orders_last_50days",
    "total_payment_last_50days",
    "num_associated_customers",
]
ENGINEERED_NUMERIC = [
    "avg_item_value",        # order_value / num_items_ordered
    "cancel_rate",           # cancelled orders / orders (last 50 days)
    "refund_rate",           # refund orders / orders (last 50 days)
    "payment_per_order",     # total payment / orders (last 50 days)
    "account_age_days",      # days between customer's first order and this order
    "is_new_account",        # account younger than 30 days
    "account_age_missing",   # first_order_datetime was missing (higher fraud rate)
    "mobile_verified",       # 1 / 0
    "has_associated_accounts",  # linked to more than one customer
]
NUMERIC_FEATURES = RAW_NUMERIC + ENGINEERED_NUMERIC

# --- categorical features --------------------------------------------------
CATEGORICAL_FEATURES = ["country_code", "collect_type", "payment_method"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Heavily right-skewed columns: log1p helps linear models (trees don't need it).
SKEWED_FEATURES = [
    "order_value", "num_items_ordered", "num_orders_last_50days",
    "num_cancelled_orders_last_50days", "num_refund_orders_last_50days",
    "total_payment_last_50days", "num_associated_customers",
    "avg_item_value", "payment_per_order",
]

# refund_value is deliberately NOT a feature. Every order with a refund is labelled
# not-fraud (fraud rate 0%), and refunds happen AFTER an order ships - but Trust & Safety
# reviews orders BEFORE they ship. Using it would leak the answer and the model would
# fail on real new orders. See notebook section 5.3.
LEAKY_COLUMNS = ["refund_value"]


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    """a / b, with 0 when b is 0 or missing."""
    a = a.astype("float64")
    b = b.astype("float64")
    out = a / b.where(b > 0)
    return out.fillna(0.0)


def join_tables(customers: pd.DataFrame, orders: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """labels + orders (inner, on country_code + order_id) + customers (left, on customer_id).

    * Orders only link to customers THROUGH labels (orders has no customer_id).
    * Inner join with orders: a label without its order (or an order without a label)
      cannot be used for training.
    * Left join with customers: keep the order even if the customer profile is missing;
      those features are imputed later.
    """
    table = labels.merge(orders, on=["country_code", "order_id"], how="inner")
    cust = customers.drop(columns=["country_code"])  # country comes from the order
    table = table.merge(cust, on="customer_id", how="left")
    return table


def add_features(table: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features to a joined table (returns a copy)."""
    t = table.copy()

    t["avg_item_value"] = _safe_div(t["order_value"], t["num_items_ordered"])
    t["cancel_rate"] = _safe_div(t["num_cancelled_orders_last_50days"], t["num_orders_last_50days"])
    t["refund_rate"] = _safe_div(t["num_refund_orders_last_50days"], t["num_orders_last_50days"])
    t["payment_per_order"] = _safe_div(t["total_payment_last_50days"], t["num_orders_last_50days"])

    first_order_day = pd.to_datetime(t["first_order_datetime"]).dt.normalize()
    age = (pd.to_datetime(t["order_date"]) - first_order_day).dt.days
    t["account_age_missing"] = age.isna().astype("int8")
    # A few customers have a first order AFTER this order date (data entry issue): treat as 0 days.
    t["account_age_days"] = age.clip(lower=0)
    t["is_new_account"] = (t["account_age_days"] < 30).astype("int8")

    t["mobile_verified"] = t["mobile_verified"].astype("float64")
    t["has_associated_accounts"] = (t["num_associated_customers"].astype("float64") > 1).astype("int8")

    for col in RAW_NUMERIC:
        t[col] = t[col].astype("float64")
    # plain object dtype so every sklearn / pandas version handles missing values the same way
    for col in CATEGORICAL_FEATURES:
        t[col] = t[col].astype("object").where(t[col].notna(), np.nan)
    return t


def build_model_table(customers: pd.DataFrame, orders: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Cleaned tables -> one modelling row per labelled order (IDs + features + target)."""
    t = add_features(join_tables(customers, orders, labels))
    return t[ID_COLS + FEATURES + LEAKY_COLUMNS + [TARGET]].reset_index(drop=True)


def make_preprocessor(scale: bool = True, min_category_count: int = 500):
    """sklearn ColumnTransformer shared by all models.

    * numeric: median imputation (+ log1p on skewed columns and scaling if scale=True)
    * categorical: one-hot; categories rarer than `min_category_count` are grouped as
      "infrequent", and categories never seen in training are ignored (safe for new batches).
    Use scale=False for tree models (Random Forest, XGBoost, LightGBM).
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

    other_numeric = [c for c in NUMERIC_FEATURES if c not in SKEWED_FEATURES]

    if scale:
        skewed = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ])
        plain = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    else:
        skewed = SimpleImputer(strategy="median")
        plain = SimpleImputer(strategy="median")

    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=min_category_count, sparse_output=False)),
    ])

    return ColumnTransformer([
        ("skewed", skewed, SKEWED_FEATURES),
        ("numeric", plain, other_numeric),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])
