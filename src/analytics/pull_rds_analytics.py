"""
Shared RDS helpers for the business-analytics modules (jayden_analytics, joshua_analytics, zin_analytics).

Deliberately tiny. Every analytics module should let RDS do the aggregation (GROUP BY / SUM / COUNT in SQL)
and bring back only the small result table. Do NOT pull whole tables into pandas: the base data alone is
~900k customers + ~950k orders + ~950k labels, which costs minutes over the network for columns nobody uses.

    from src.analytics.pull_rds_analytics import run_sql_query, fetch_etl_batches
    df = run_sql_query("SELECT payment_method, COUNT(*) AS n FROM orders GROUP BY payment_method")

To run all the analytics modules together (what the ETL / Prefect flow calls), use
src/analytics/run_analytics.py.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd
from sqlalchemy import text

from src.db.load_rds import get_engine

if TYPE_CHECKING:
    from sqlalchemy.engine import Engine


def run_sql_query(sql: str, params: dict[str, Any] | None = None, engine: Engine | None = None) -> pd.DataFrame:
    """Execute one read-only SQL query against RDS and return the (small) result as a DataFrame."""
    eng = engine or get_engine()
    with eng.connect() as conn:
        return pd.read_sql(text(sql), con=conn, params=params or {})


def fetch_etl_batches(engine: Engine | None = None) -> pd.DataFrame:
    """The ETL audit trail (one row per load), newest first. Used for the report headers."""
    return run_sql_query(
        """
        SELECT id, batch_tag, loaded_at, customers_rows, orders_rows, labels_rows
        FROM etl_batches
        ORDER BY loaded_at DESC, id DESC
        """,
        engine=engine,
    )
