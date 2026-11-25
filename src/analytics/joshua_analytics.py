"""
PBI-23: Joshua's Individual Business Analytics Module for SP-buy Trust & Safety.

Imports the shared RDS retrieval helpers from `src.analytics.pull_rds_analytics`,
executes 3 SQL business queries across combined historical and newly arrived batches,
and generates Seaborn/Matplotlib charts + an HTML dashboard in `reports/joshua/`.

Run standalone from repo root:
    python -m src.analytics.joshua_analytics
    python -m src.analytics.joshua_analytics --batch-tag etl_02
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sqlalchemy.engine import Engine

from src.analytics.pull_rds_analytics import pull_all_for_analytics, run_sql_query
from src.db.load_rds import get_engine

log = logging.getLogger(__name__)


def query_1_channel_risk_matrix(
    batch_tag: str | None = None,
    engine: Engine | None = None,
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
    return run_sql_query(sql, params=params, engine=engine)


def query_2_tenure_and_verification(
    batch_tag: str | None = None,
    engine: Engine | None = None,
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
    return run_sql_query(sql, params=params, engine=engine)


def query_3_linked_rings_and_top_customers(
    batch_tag: str | None = None,
    engine: Engine | None = None,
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

    ring_df = run_sql_query(ring_sql, params=params, engine=engine)
    top_cust_df = run_sql_query(top_cust_sql, params=params, engine=engine)
    return ring_df, top_cust_df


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


def run_joshua_analytics(
    batch_tag: str | None = None,
    output_dir: str | Path = "reports/joshua",
    engine: Engine | None = None,
) -> dict[str, Any]:
    """
    Entry point callable standalone or as a Prefect task whenever a new batch arrives in RDS.
    """
    eng = engine or get_engine()
    out_path = Path(output_dir)

    # Pull shared RDS snapshot (audit trail + base/joined tables)
    snapshot = pull_all_for_analytics(batch_tag=batch_tag, engine=eng)
    batches_df = snapshot["etl_batches"]

    # Execute 3 analytical SQL queries on RDS
    q1_df = query_1_channel_risk_matrix(batch_tag=batch_tag, engine=eng)
    q2_df = query_2_tenure_and_verification(batch_tag=batch_tag, engine=eng)
    ring_df, top_cust_df = query_3_linked_rings_and_top_customers(batch_tag=batch_tag, engine=eng)

    chart_paths = generate_charts(q1_df, q2_df, ring_df, top_cust_df, out_path)

    html_path = out_path / "trust_safety_report.html"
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

    return {
        "batches": batches_df,
        "q1_channel": q1_df,
        "q2_tenure": q2_df,
        "q3_rings": ring_df,
        "q3_top_customers": top_cust_df,
        "report_path": str(html_path),
        "charts": [str(p) for p in chart_paths],
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Run Joshua's PBI-23 Trust & Safety analytics on AWS RDS.")
    parser.add_argument("--batch-tag", default=None, help="Optional batch_tag filter (default: all batches in RDS).")
    parser.add_argument("--output-dir", default="reports/joshua", help="Directory for charts and HTML report.")
    args = parser.parse_args()

    res = run_joshua_analytics(batch_tag=args.batch_tag, output_dir=args.output_dir)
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