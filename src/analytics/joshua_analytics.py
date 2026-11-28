"""
PBI-23: Joshua's business analytics for SP-buy Trust & Safety analysts.

Three questions, each answered by a SQL query that runs INSIDE RDS over the ENTIRE dataset
(historical base data + every ETL batch loaded so far unless --batch-tag is passed), so only
small aggregate tables travel to Python. Pandas / matplotlib / seaborn then turn them into
charts and a report:

  Q1  Channel risk matrix          Which payment method + collection type combinations carry the
                                   highest fraud rate and cumulative fraud GMV (SGD)?
  Q2  Account tenure & mobile      How do fraud rate and exposure change across account age cohorts
      verification                 (including the <=1d legacy cutoff) split by mobile_verified?
  Q3  Linked rings & repeat fraud  How does multi-account clustering (num_associated_customers)
                                   escalate fraud rate, and who are the top 15 repeat-fraud accounts?

Outputs (default reports/joshua/):
three PNG charts + ONE HTML report (trust_safety_report.html).

Run from the repo root (no other analytics file is needed):
    python -m src.analytics.joshua_analytics               # run + open the report in the browser
    python -m src.analytics.joshua_analytics --no-open     # run only
    python -m src.analytics.joshua_analytics --batch-tag etl_02
Prefect flow for the same analysis:  python -m src.analytics.joshua_flow

From other code (e.g. the ETL pipeline) - never opens a browser unless asked:
    from src.analytics.joshua_analytics import run_joshua_analytics
    result = run_joshua_analytics()                        # result["report_path"], result["findings"]

Configuration (never hard-coded): DB_HOST / DB_USER / DB_PASSWORD / DB_NAME from .env, through
src.db.load_rds.get_engine().
"""

from __future__ import annotations

import argparse
import functools
import logging
import time
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

log = logging.getLogger(__name__)

REPORT_DIR = Path("reports/joshua")
REPORT_NAME = "trust_safety_report.html"


class AnalyticsError(RuntimeError):
    """A query or the data scope check failed; the message says which and what to try."""


# ---------------------------------------------------------------------------------------------
# Database access (self-contained: no shared analytics utility file, matching Jayden's pattern)
# ---------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _default_engine():
    """One shared engine (connection pool) per process, built from .env by the team's get_engine()."""
    try:
        from src.db.load_rds import get_engine
        return get_engine()
    except SystemExit as exc:
        raise AnalyticsError(f"Database configuration incomplete: {exc}") from exc


def _hint(exc: BaseException) -> str:
    name, msg = type(exc).__name__, str(exc)
    if "OperationalError" in name or "Can't connect" in msg or "timed out" in msg or "Lost connection" in msg:
        return ("cannot reach RDS: check DB_HOST / DB_USER / DB_PASSWORD in .env, that the RDS instance is running "
                "(AWS Learner Lab started) and that its security group allows this computer")
    if "ProgrammingError" in name or "doesn't exist" in msg or "Unknown column" in msg:
        return "a table or column is missing: run src/db/schema.sql and load a batch first (python -m src.db.load_rds)"
    return ""


def _query(
    sql: str,
    name: str,
    params: dict[str, Any] | None = None,
    engine: Any = None,
) -> pd.DataFrame:
    """Run one read-only SQL query and return its result. Failures name the query and give a hint."""
    from sqlalchemy import text

    eng = engine or _default_engine()
    t0 = time.time()
    try:
        with eng.connect() as conn:
            df = pd.read_sql(text(sql), con=conn, params=params or {})
    except Exception as exc:  # noqa: BLE001
        hint = _hint(exc)
        raise AnalyticsError(
            f"Query '{name}' failed: {type(exc).__name__}: {exc}" + (f"  Hint: {hint}" if hint else "")
        ) from exc
    secs = time.time() - t0
    log.info("%s: %s rows back from RDS in %.1fs", name, f"{len(df):,}", secs)
    return df


def _num(df: pd.DataFrame, ints: tuple[str, ...] = (), floats: tuple[str, ...] = ()) -> pd.DataFrame:
    """MySQL SUM()/AVG() come back as DECIMAL (object): turn them into proper int / float columns."""
    for c in ints:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c]).fillna(0).astype("int64")
    for c in floats:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c]).fillna(0.0).astype("float64")
    return df


def quick_scope(engine: Any = None) -> pd.DataFrame:
    """Labelled orders and fraud per batch_tag, straight from the labels table."""
    df = _num(
        _query(
            "SELECT COALESCE(batch_tag, 'unknown') AS batch_tag, COUNT(*) AS labelled_orders, "
            "SUM(is_fraud) AS fraud_orders FROM labels GROUP BY COALESCE(batch_tag, 'unknown') ORDER BY 1",
            "Scope check",
            engine=engine,
        ),
        ints=("labelled_orders", "fraud_orders"),
    )
    if df.empty:
        raise AnalyticsError("RDS has no labels. Load a batch first: python -m src.db.load_rds")
    return df


def fetch_etl_batches(engine: Any = None) -> pd.DataFrame:
    """ETL audit trail (newest first). Missing table is not fatal: the report just omits it."""
    try:
        return _query(
            "SELECT id, batch_tag, loaded_at, customers_rows, orders_rows, labels_rows "
            "FROM etl_batches ORDER BY loaded_at DESC, id DESC LIMIT 10",
            "ETL batch log",
            engine=engine,
        )
    except AnalyticsError as exc:
        log.warning("%s - report will not show the ETL batch log", exc)
        return pd.DataFrame(columns=["id", "batch_tag", "loaded_at", "customers_rows", "orders_rows", "labels_rows"])


# ---------------------------------------------------------------------------------------------
# Analytical Queries (Q1, Q2, Q3)
# ---------------------------------------------------------------------------------------------
def query_1_channel_risk_matrix(
    batch_tag: str | None = None,
    engine: Any = None,
) -> pd.DataFrame:
    """
    Query 1: Payment Method & Collection Type Risk Matrix.
    Identifies which payment + fulfillment combinations drive the highest fraud rate
    and cumulative SGD financial exposure.
    """
    where_clause = "WHERE l.batch_tag = :batch_tag" if batch_tag else ""
    params = {"batch_tag": batch_tag} if batch_tag else None

    sql = f"""
        SELECT
            o.payment_method,
            COALESCE(o.collect_type, 'Unknown') AS collect_type,
            COUNT(*) AS total_orders,
            SUM(l.is_fraud) AS fraud_orders,
            ROUND(100.0 * AVG(l.is_fraud), 2) AS fraud_rate_pct,
            ROUND(AVG(CASE WHEN l.is_fraud = 1 THEN o.order_value END), 2) AS avg_fraud_order_sgd,
            ROUND(SUM(CASE WHEN l.is_fraud = 1 THEN o.order_value ELSE 0 END), 2) AS total_fraud_gmv_sgd,
            ROUND(SUM(CASE WHEN l.is_fraud = 1 THEN COALESCE(o.refund_value, 0) ELSE 0 END), 2) AS total_fraud_refund_sgd
        FROM orders o
        INNER JOIN labels l
            ON o.country_code = l.country_code
           AND o.order_id = l.order_id
        {where_clause}
        GROUP BY o.payment_method, COALESCE(o.collect_type, 'Unknown')
        HAVING COUNT(*) >= 20
        ORDER BY total_fraud_gmv_sgd DESC, fraud_rate_pct DESC
    """
    df = _query(sql, "Q1 channel risk matrix", params=params, engine=engine)
    return _num(
        df,
        ints=("total_orders", "fraud_orders"),
        floats=("fraud_rate_pct", "avg_fraud_order_sgd", "total_fraud_gmv_sgd", "total_fraud_refund_sgd"),
    )


def query_2_tenure_and_verification(
    batch_tag: str | None = None,
    engine: Any = None,
) -> pd.DataFrame:
    """
    Query 2: Account Tenure Cohort & Mobile Verification Vulnerability.
    Evaluates how fraud rate and fraud GMV behave across account age buckets
    (including the legacy <=1 day rule cutoff) split by mobile_verified status.
    """
    where_clause = "WHERE l.batch_tag = :batch_tag" if batch_tag else ""
    params = {"batch_tag": batch_tag} if batch_tag else None

    sql = f"""
        SELECT
            CASE
                WHEN c.first_order_datetime IS NULL THEN 'Unknown'
                WHEN TIMESTAMPDIFF(DAY, c.first_order_datetime, o.order_date) <= 1 THEN '0-1d (Legacy Cutoff)'
                WHEN TIMESTAMPDIFF(DAY, c.first_order_datetime, o.order_date) <= 7 THEN '2-7d (New)'
                WHEN TIMESTAMPDIFF(DAY, c.first_order_datetime, o.order_date) <= 30 THEN '8-30d (Early)'
                WHEN TIMESTAMPDIFF(DAY, c.first_order_datetime, o.order_date) <= 90 THEN '31-90d (Growing)'
                ELSE '90d+ (Established)'
            END AS tenure_cohort,
            CASE
                WHEN c.mobile_verified = 1 THEN 'Verified'
                WHEN c.mobile_verified = 0 THEN 'Unverified'
                ELSE 'Unknown'
            END AS verification_status,
            COUNT(*) AS total_orders,
            SUM(l.is_fraud) AS fraud_orders,
            ROUND(100.0 * AVG(l.is_fraud), 2) AS fraud_rate_pct,
            ROUND(AVG(o.order_value), 2) AS avg_order_sgd,
            ROUND(SUM(CASE WHEN l.is_fraud = 1 THEN o.order_value ELSE 0 END), 2) AS fraud_gmv_sgd
        FROM orders o
        INNER JOIN labels l
            ON o.country_code = l.country_code
           AND o.order_id = l.order_id
        LEFT JOIN customers c
            ON l.customer_id = c.customer_id
        {where_clause}
        GROUP BY tenure_cohort, verification_status
        ORDER BY
            FIELD(
                tenure_cohort,
                '0-1d (Legacy Cutoff)',
                '2-7d (New)',
                '8-30d (Early)',
                '31-90d (Growing)',
                '90d+ (Established)',
                'Unknown'
            ),
            verification_status
    """
    df = _query(sql, "Q2 tenure & verification", params=params, engine=engine)
    return _num(
        df,
        ints=("total_orders", "fraud_orders"),
        floats=("fraud_rate_pct", "avg_order_sgd", "fraud_gmv_sgd"),
    )


def query_3_linked_rings_and_top_customers(
    batch_tag: str | None = None,
    engine: Any = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Query 3: Linked-Account Ring Escalation & Top 15 Repeat-Fraud Customers.
    Quantifies how multi-account clustering (`num_associated_customers`) amplifies fraud rate
    and ranks the top 15 individual accounts by cumulative fraud GMV (SGD).
    """
    where_clause = "WHERE l.batch_tag = :batch_tag" if batch_tag else ""
    params = {"batch_tag": batch_tag} if batch_tag else None

    ring_sql = f"""
        SELECT
            CASE
                WHEN c.num_associated_customers IS NULL OR c.num_associated_customers = 0 THEN '0 (Isolated)'
                WHEN c.num_associated_customers BETWEEN 1 AND 3 THEN '1-3 (Small Ring)'
                WHEN c.num_associated_customers BETWEEN 4 AND 10 THEN '4-10 (Medium Ring)'
                ELSE '11+ (Large Ring)'
            END AS linked_ring_tier,
            COUNT(DISTINCT l.customer_id) AS unique_customers,
            COUNT(*) AS total_orders,
            SUM(l.is_fraud) AS fraud_orders,
            ROUND(100.0 * AVG(l.is_fraud), 2) AS fraud_rate_pct,
            ROUND(SUM(CASE WHEN l.is_fraud = 1 THEN o.order_value ELSE 0 END), 2) AS fraud_gmv_sgd
        FROM orders o
        INNER JOIN labels l
            ON o.country_code = l.country_code
           AND o.order_id = l.order_id
        LEFT JOIN customers c
            ON l.customer_id = c.customer_id
        {where_clause}
        GROUP BY linked_ring_tier
        ORDER BY FIELD(
            linked_ring_tier,
            '0 (Isolated)',
            '1-3 (Small Ring)',
            '4-10 (Medium Ring)',
            '11+ (Large Ring)'
        )
    """

    top_cust_sql = f"""
        SELECT
            l.country_code,
            l.customer_id,
            c.mobile_verified,
            c.num_associated_customers,
            c.num_refund_orders_last_50days,
            COUNT(*) AS total_orders,
            SUM(l.is_fraud) AS fraud_orders,
            ROUND(100.0 * AVG(l.is_fraud), 2) AS fraud_rate_pct,
            ROUND(SUM(CASE WHEN l.is_fraud = 1 THEN o.order_value ELSE 0 END), 2) AS total_fraud_gmv_sgd
        FROM labels l
        INNER JOIN orders o
            ON l.country_code = o.country_code
           AND l.order_id = o.order_id
        LEFT JOIN customers c
            ON l.customer_id = c.customer_id
        {where_clause}
        GROUP BY
            l.country_code,
            l.customer_id,
            c.mobile_verified,
            c.num_associated_customers,
            c.num_refund_orders_last_50days
        HAVING SUM(l.is_fraud) >= 1
        ORDER BY total_fraud_gmv_sgd DESC, fraud_orders DESC
        LIMIT 15
    """

    ring_df = _num(
        _query(ring_sql, "Q3a linked account rings", params=params, engine=engine),
        ints=("unique_customers", "total_orders", "fraud_orders"),
        floats=("fraud_rate_pct", "fraud_gmv_sgd"),
    )
    top_cust_df = _num(
        _query(top_cust_sql, "Q3b top repeat fraud customers", params=params, engine=engine),
        ints=("total_orders", "fraud_orders"),
        floats=("fraud_rate_pct", "total_fraud_gmv_sgd"),
    )
    return ring_df, top_cust_df


# ---------------------------------------------------------------------------------------------
# Charts & Report
# ---------------------------------------------------------------------------------------------
def generate_charts(
    q1_df: pd.DataFrame,
    q2_df: pd.DataFrame,
    ring_df: pd.DataFrame,
    top_cust_df: pd.DataFrame,
    output_dir: Path,
) -> list[Path]:
    """Render and save 3 Seaborn/Matplotlib visual charts for Trust & Safety analysts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    saved: list[Path] = []

    # 1. Channel Risk Matrix (Heatmap + Top Fraud GMV Bars)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    pivot_rate = q1_df.pivot(index="payment_method", columns="collect_type", values="fraud_rate_pct")
    sns.heatmap(pivot_rate, annot=True, fmt=".1f", cmap="YlOrRd", ax=axes[0], cbar_kws={"label": "Fraud Rate (%)"})
    axes[0].set_title("Q1a: Fraud Rate (%) by Payment & Collection Type")
    axes[0].set_xlabel("Collection Type")
    axes[0].set_ylabel("Payment Method")

    top_ch = q1_df.head(8).copy()
    top_ch["channel"] = top_ch["payment_method"] + " | " + top_ch["collect_type"]
    sns.barplot(data=top_ch, x="total_fraud_gmv_sgd", y="channel", ax=axes[1], color="#d95f02")
    axes[1].set_title("Q1b: Top Channels by Cumulative Fraud GMV (SGD)")
    axes[1].set_xlabel("Total Fraud GMV (SGD)")
    axes[1].set_ylabel("")
    plt.tight_layout()
    p1 = output_dir / "q1_channel_risk_matrix.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Tenure Cohort x Mobile Verification
    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.barplot(data=q2_df, x="tenure_cohort", y="fraud_rate_pct", hue="verification_status", ax=ax)
    ax.set_title("Q2: Fraud Rate (%) by Account Age Cohort & Mobile Verification")
    ax.set_xlabel("Account Age at Order Placement")
    ax.set_ylabel("Fraud Rate (%)")
    ax.legend(title="Mobile Verification")
    plt.xticks(rotation=15)
    plt.tight_layout()
    p2 = output_dir / "q2_tenure_verification_risk.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Linked Account Ring Escalation + Top Repeat Fraud Customers
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    sns.barplot(data=ring_df, x="linked_ring_tier", y="fraud_rate_pct", ax=axes[0], color="#7570b3")
    axes[0].set_title("Q3a: Fraud Rate Escalation by Linked Account Ring Size")
    axes[0].set_xlabel("Associated Customers Tier")
    axes[0].set_ylabel("Fraud Rate (%)")
    axes[0].tick_params(axis="x", rotation=15)

    top10 = top_cust_df.head(10).copy()
    top10["cust_label"] = top10["country_code"] + "-" + top10["customer_id"].astype(str).str[:8]
    sns.barplot(data=top10, x="total_fraud_gmv_sgd", y="cust_label", ax=axes[1], color="#e7298a")
    axes[1].set_title("Q3b: Top 10 Customers by Cumulative Fraud GMV (SGD)")
    axes[1].set_xlabel("Total Fraud GMV (SGD)")
    axes[1].set_ylabel("Customer (Country-ID)")
    plt.tight_layout()
    p3 = output_dir / "q3_linked_rings_top_customers.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    return saved


def open_in_browser(path: str | Path) -> bool:
    """Open the report in the default web browser. Returns False if that is not possible."""
    uri = Path(path).resolve().as_uri()
    try:
        ok = bool(webbrowser.open(uri, new=2))
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not open a browser (%s). Open this file manually: %s", exc, uri)
        return False
    if not ok:
        log.warning("No web browser could be opened automatically. Open this file manually: %s", uri)
    return ok


def run_joshua_analytics(
    batch_tag: str | None = None,
    output_dir: str | Path = REPORT_DIR,
    engine: Any = None,
    open_browser: bool = False,
) -> dict[str, Any]:
    """
    Entry point callable standalone, by run_analytics.py, or as a Prefect task.
    """
    eng = engine or _default_engine()
    out_path = Path(output_dir)

    batches_df = fetch_etl_batches(engine=eng)
    q1_df = query_1_channel_risk_matrix(batch_tag=batch_tag, engine=eng)
    q2_df = query_2_tenure_and_verification(batch_tag=batch_tag, engine=eng)
    ring_df, top_cust_df = query_3_linked_rings_and_top_customers(batch_tag=batch_tag, engine=eng)

    chart_paths = generate_charts(q1_df, q2_df, ring_df, top_cust_df, out_path)

    html_path = out_path / REPORT_NAME
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    scope_label = batch_tag if batch_tag else "ALL CUMULATIVE BATCHES"

    html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>SP-buy Trust &amp; Safety Analytics (Joshua)</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; color: #222; }}
    h1, h2 {{ color: #1b365d; }}
    table {{ border-collapse: collapse; width: 100%; margin-bottom: 24px; font-size: 13px; }}
    th, td {{ border: 1px solid #ccc; padding: 6px 10px; text-align: left; }}
    th {{ background-color: #f0f4f8; }}
    img {{ max-width: 100%; border: 1px solid #ddd; margin-bottom: 28px; }}
  </style>
</head>
<body>
  <h1>SP-buy Trust &amp; Safety Business Analytics</h1>
  <p><strong>Generated at:</strong> {generated_at} | <strong>Data Scope:</strong> {scope_label}</p>

  <h2>0. RDS ETL Batch Audit Trail</h2>
  {batches_df.to_html(index=False)}

  <h2>1. Payment Method &amp; Collection Type Risk Matrix</h2>
  {q1_df.to_html(index=False)}
  <img src="q1_channel_risk_matrix.png" alt="Channel Risk Matrix">

  <h2>2. Account Tenure &amp; Mobile Verification Vulnerability</h2>
  {q2_df.to_html(index=False)}
  <img src="q2_tenure_verification_risk.png" alt="Tenure and Verification Risk">

  <h2>3. Linked-Account Rings &amp; Top Repeat Fraud Customers</h2>
  <h3>3a. Fraud Escalation by Linked Account Tier</h3>
  {ring_df.to_html(index=False)}
  <h3>3b. Top 15 High-Loss Fraud Customers</h3>
  {top_cust_df.to_html(index=False)}
  <img src="q3_linked_rings_top_customers.png" alt="Linked Rings and Top Customers">
</body>
</html>
"""
    html_path.write_text(html, encoding="utf-8")
    log.info("Joshua analytics completed. Report saved to %s", html_path.resolve())

    if open_browser:
        open_in_browser(html_path)

    return {
        "batches": batches_df,
        "q1_channel": q1_df,
        "q2_tenure": q2_df,
        "q3_rings": ring_df,
        "q3_top_customers": top_cust_df,
        "report_path": str(html_path.resolve()),
        "charts": [str(p) for p in chart_paths],
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Run Joshua's PBI-23 Trust & Safety analytics on AWS RDS.")
    parser.add_argument("--batch-tag", default=None, help="Optional batch_tag filter (default: all batches in RDS).")
    parser.add_argument("--output-dir", default=str(REPORT_DIR), help="Directory for charts and HTML report.")
    parser.add_argument("--no-open", action="store_true", help="Do not open the report in the web browser.")
    args = parser.parse_args()

    try:
        res = run_joshua_analytics(
            batch_tag=args.batch_tag,
            output_dir=args.output_dir,
            open_browser=not args.no_open,
        )
    except AnalyticsError as exc:
        log.error("%s", exc)
        raise SystemExit(1) from exc

    print("\n=== QUERY 1: CHANNEL RISK MATRIX (TOP 10) ===")
    print(res["q1_channel"].head(10).to_string(index=False))
    print("\n=== QUERY 2: TENURE & VERIFICATION ===")
    print(res["q2_tenure"].to_string(index=False))
    print("\n=== QUERY 3A: LINKED ACCOUNT RINGS ===")
    print(res["q3_rings"].to_string(index=False))
    print("\n=== QUERY 3B: TOP 15 FRAUD CUSTOMERS ===")
    print(res["q3_top_customers"].to_string(index=False))
    print(f"\nReport written to: {res['report_path']}")


if __name__ == "__main__":
    main()