"""
Shared RDS data-retrieval module for SP-buy business analytics.

Designed to be imported by each team member's individual analytics module
and invoked inside an orchestrator (e.g., Prefect) whenever a new batch lands in RDS.

Example usage in a member's individual script:
    from src.analytics.pull_rds_analytics import pull_all_for_analytics, run_sql_query

    data = pull_all_for_analytics()               # cumulative data across all batches
    df_latest = pull_all_for_analytics("etl_02")  # filter to a specific batch_tag
    custom_df = run_sql_query("SELECT payment_method, COUNT(*) AS n FROM orders GROUP BY 1")
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.db.load_rds import get_engine

log = logging.getLogger(__name__)


def run_sql_query(
    sql: str,
    params: dict[str, Any] | None = None,
    engine: Engine | None = None,
) -> pd.DataFrame:
    """Execute any read-only SQL query against RDS and return a DataFrame."""
    eng = engine or get_engine()
    with eng.connect() as conn:
        return pd.read_sql(text(sql), con=conn, params=params or {})


def fetch_etl_batches(engine: Engine | None = None) -> pd.DataFrame:
    """Retrieve the ETL audit trail from `etl_batches`."""
    return run_sql_query(
        """
        SELECT id, batch_tag, loaded_at, customers_rows, orders_rows, labels_rows
        FROM etl_batches
        ORDER BY loaded_at DESC, id DESC
        """,
        engine=engine,
    )


def fetch_table(
    table_name: str,
    batch_tag: str | None = None,
    engine: Engine | None = None,
) -> pd.DataFrame:
    """Pull `customers`, `orders`, or `labels` from RDS, optionally filtered by `batch_tag`."""
    allowed = {"customers", "orders", "labels"}
    if table_name not in allowed:
        raise ValueError(f"Unsupported table '{table_name}'. Choose from {sorted(allowed)}.")

    if batch_tag:
        df = run_sql_query(
            f"SELECT * FROM {table_name} WHERE batch_tag = :batch_tag",
            params={"batch_tag": batch_tag},
            engine=engine,
        )
    else:
        df = run_sql_query(f"SELECT * FROM {table_name}", engine=engine)

    for id_col in ("customer_id", "order_id", "country_code"):
        if id_col in df.columns:
            df[id_col] = df[id_col].astype("string")
    if "first_order_datetime" in df.columns:
        df["first_order_datetime"] = pd.to_datetime(df["first_order_datetime"], errors="coerce")
    if "order_date" in df.columns:
        df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")

    return df


def fetch_analytics_dataset(
    batch_tag: str | None = None,
    engine: Engine | None = None,
) -> pd.DataFrame:
    """
    Pull the joined analytics dataset (`labels` INNER JOIN `orders` LEFT JOIN `customers`),
    matching `v_model_table` in schema.sql plus `batch_tag` columns and derived helper fields.
    """
    where_clause = "WHERE l.batch_tag = :batch_tag" if batch_tag else ""
    params = {"batch_tag": batch_tag} if batch_tag else None

    sql = f"""
        SELECT
            l.country_code,
            l.order_id,
            l.customer_id,
            l.is_fraud,
            l.batch_tag AS label_batch_tag,
            o.collect_type,
            o.payment_method,
            o.order_value,
            o.num_items_ordered,
            o.refund_value,
            o.order_date,
            o.batch_tag AS order_batch_tag,
            c.mobile_verified,
            c.num_orders_last_50days,
            c.num_cancelled_orders_last_50days,
            c.num_refund_orders_last_50days,
            c.total_payment_last_50days,
            c.num_associated_customers,
            c.first_order_datetime
        FROM labels l
        INNER JOIN orders o
            ON o.country_code = l.country_code
           AND o.order_id = l.order_id
        LEFT JOIN customers c
            ON c.customer_id = l.customer_id
        {where_clause}
    """
    df = run_sql_query(sql, params=params, engine=engine)

    for col in ("country_code", "order_id", "customer_id", "collect_type", "payment_method"):
        if col in df.columns:
            df[col] = df[col].astype("string")
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    df["first_order_datetime"] = pd.to_datetime(df["first_order_datetime"], errors="coerce")

    df["account_age_days"] = (df["order_date"] - df["first_order_datetime"]).dt.days
    df["net_order_value"] = df["order_value"].fillna(0.0) - df["refund_value"].fillna(0.0)

    return df


def pull_all_for_analytics(
    batch_tag: str | None = None,
    engine: Engine | None = None,
) -> dict[str, pd.DataFrame]:
    """Pull audit logs, base tables, and the joined analytics DataFrame in one shared engine session."""
    eng = engine or get_engine()
    data = {
        "etl_batches": fetch_etl_batches(engine=eng),
        "customers": fetch_table("customers", batch_tag=batch_tag, engine=eng),
        "orders": fetch_table("orders", batch_tag=batch_tag, engine=eng),
        "labels": fetch_table("labels", batch_tag=batch_tag, engine=eng),
        "analytics": fetch_analytics_dataset(batch_tag=batch_tag, engine=eng),
    }
    log.info(
        "Pulled RDS snapshot (batch_tag=%s): %d joined rows (fraud_rate=%.2f%%)",
        batch_tag or "ALL",
        len(data["analytics"]),
        100.0 * data["analytics"]["is_fraud"].mean() if len(data["analytics"]) else 0.0,
    )
    return data


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Pull SP-buy data from AWS RDS for business analytics.")
    parser.add_argument("--batch-tag", default=None, help="Optional batch_tag filter (default: all batches).")
    parser.add_argument("--save-dir", default=None, help="Optional directory to export CSV snapshots.")
    args = parser.parse_args()

    data = pull_all_for_analytics(batch_tag=args.batch_tag)
    print(f"Pulled {len(data['analytics']):,} joined rows across {len(data['etl_batches'])} ETL batch(es).")

    if args.save_dir:
        out_dir = Path(args.save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        suffix = args.batch_tag or "all"
        for name, frame in data.items():
            frame.to_csv(out_dir / f"{name}_{suffix}.csv", index=False)


if __name__ == "__main__":
    main()