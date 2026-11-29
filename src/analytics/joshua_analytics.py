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
three PNG charts + ONE self-contained HTML report (trust_safety_report.html) with embedded charts.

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
import base64
import functools
import html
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

MIN_CHANNEL_ORDERS = 500   # minimum channel volume when highlighting highest fraud rate
MIN_GROUP_ORDERS = 300     # minimum cohort volume when highlighting riskiest tenure/verification group


class AnalyticsError(RuntimeError):
    """A query or the data scope check failed; the message says which and what to try."""


# ---------------------------------------------------------------------------------------------
# Database access (self-contained: no shared analytics utility file)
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
            ROUND(SUM(CASE WHEN l.is_fraud = 1 THEN o.order_value ELSE 0 END), 2) AS total_fraud_gmv_sgd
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
        floats=("fraud_rate_pct", "avg_fraud_order_sgd", "total_fraud_gmv_sgd"),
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
# Key Findings (shared by HTML report, CLI, and Prefect artifacts)
# ---------------------------------------------------------------------------------------------
def summarise_findings(
    q1_df: pd.DataFrame,
    q2_df: pd.DataFrame,
    ring_df: pd.DataFrame,
    top_cust_df: pd.DataFrame,
) -> dict[str, list[str]]:
    """Plain-language findings per question, generated dynamically from current RDS tables."""
    out: dict[str, list[str]] = {"q1": [], "q2": [], "q3": []}

    if not q1_df.empty:
        top = q1_df.sort_values("total_fraud_gmv_sgd", ascending=False).iloc[0]
        out["q1"].append(
            f"Largest fraud exposure: {top['payment_method']} / {top['collect_type']} - "
            f"SGD {top['total_fraud_gmv_sgd']:,.0f} across {int(top['fraud_orders']):,} fraud orders "
            f"({top['fraud_rate_pct']:.1f}% fraud rate)."
        )
        vol_q1 = q1_df[q1_df["total_orders"] >= MIN_CHANNEL_ORDERS]
        pool = vol_q1 if not vol_q1.empty else q1_df
        min_n = MIN_CHANNEL_ORDERS if not vol_q1.empty else 20
        riskiest = pool.sort_values("fraud_rate_pct", ascending=False).iloc[0]
        out["q1"].append(
            f"Highest fraud rate (at least {min_n:,} orders): {riskiest['payment_method']} / "
            f"{riskiest['collect_type']} at {riskiest['fraud_rate_pct']:.1f}% "
            f"({int(riskiest['fraud_orders']):,} of {int(riskiest['total_orders']):,} orders)."
        )

    big = q2_df[q2_df["total_orders"] >= MIN_GROUP_ORDERS] if not q2_df.empty else q2_df
    if not big.empty:
        top = big.sort_values("fraud_rate_pct", ascending=False).iloc[0]
        out["q2"].append(
            f"Riskiest account profile (at least {MIN_GROUP_ORDERS:,} orders): {top['tenure_cohort']} and "
            f"{top['verification_status']} - {top['fraud_rate_pct']:.1f}% fraud over {int(top['total_orders']):,} orders."
        )
    if not q2_df.empty:
        by_ver = q2_df.groupby("verification_status").apply(
            lambda d: 100.0 * d["fraud_orders"].sum() / d["total_orders"].sum(), include_groups=False
        )
        if {"Verified", "Unverified"} <= set(by_ver.index):
            out["q2"].append(
                f"Mobile verification: {by_ver['Verified']:.1f}% fraud when verified vs "
                f"{by_ver['Unverified']:.1f}% when not (verified accounts remain vulnerable when newly created)."
            )

    if not ring_df.empty:
        non_empty = ring_df[ring_df["total_orders"] >= MIN_GROUP_ORDERS]
        r_pool = non_empty if len(non_empty) >= 2 else ring_df
        lo, hi = r_pool.iloc[0], r_pool.iloc[-1]
        out["q3"].append(
            f"Linked-account rings escalate fraud: {lo['linked_ring_tier']} {lo['fraud_rate_pct']:.1f}% "
            f"vs {hi['linked_ring_tier']} {hi['fraud_rate_pct']:.1f}% "
            f"({hi['fraud_rate_pct'] / max(lo['fraud_rate_pct'], 0.01):.1f}x)."
        )
    if not top_cust_df.empty:
        c = top_cust_df.iloc[0]
        out["q3"].append(
            f"Worst customer by fraud value: {c['country_code']}-{str(c['customer_id'])[:8]} with "
            f"{int(c['fraud_orders'])} fraud orders worth SGD {c['total_fraud_gmv_sgd']:,.0f}."
        )
    return out


# ---------------------------------------------------------------------------------------------
# Charts & Report
# ---------------------------------------------------------------------------------------------
def generate_charts(
    q1_df: pd.DataFrame,
    q2_df: pd.DataFrame,
    ring_df: pd.DataFrame,
    top_cust_df: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Path]:
    """Render and save 3 Seaborn/Matplotlib visual charts for Trust & Safety analysts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")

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

    return {"q1": p1, "q2": p2, "q3": p3}


def _img_tag(path: Path, alt: str) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{encoded}">'


def _format_table(df: pd.DataFrame, ints: tuple[str, ...] = (), dec: dict[str, int] | None = None) -> str:
    out = df.copy()
    for c in ints:
        if c in out.columns:
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{int(v):,}")
    for c, nd in (dec or {}).items():
        if c in out.columns:
            out[c] = out[c].map(lambda v, nd=nd: "" if pd.isna(v) else f"{v:,.{nd}f}")
    return out.to_html(index=False, border=0, classes="tbl", na_rep="")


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

    scope_df = quick_scope(engine=eng)
    batches_df = fetch_etl_batches(engine=eng)
    q1_df = query_1_channel_risk_matrix(batch_tag=batch_tag, engine=eng)
    q2_df = query_2_tenure_and_verification(batch_tag=batch_tag, engine=eng)
    ring_df, top_cust_df = query_3_linked_rings_and_top_customers(batch_tag=batch_tag, engine=eng)

    findings = summarise_findings(q1_df, q2_df, ring_df, top_cust_df)
    charts = generate_charts(q1_df, q2_df, ring_df, top_cust_df, out_path)

    total_matched_orders = int(q2_df["total_orders"].sum())
    total_fraud_orders = int(q2_df["fraud_orders"].sum())
    overall_fraud_pct = 100.0 * total_fraud_orders / max(total_matched_orders, 1)
    batches_list = [batch_tag] if batch_tag else scope_df["batch_tag"].astype(str).tolist()
    scope_label = f"Batch '{batch_tag}'" if batch_tag else f"ALL CUMULATIVE BATCHES ({', '.join(batches_list)})"

    li = lambda items: "".join(f"<li>{html.escape(x)}</li>" for x in items) or "<li>Not enough data yet.</li>"

    html_path = out_path / REPORT_NAME
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    report_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>SP-buy Trust &amp; Safety Analytics (Joshua)</title>
  <style>
    body {{ font-family: Segoe UI, Arial, sans-serif; margin: 28px auto; max-width: 1150px; padding: 0 16px; color: #191919; line-height: 1.5; }}
    h1, h2 {{ color: #1b365d; }}
    h2 {{ margin-top: 36px; border-bottom: 2px solid #e3e8ef; padding-bottom: 4px; }}
    h3 {{ margin-bottom: 6px; color: #1b365d; }}
    .meta {{ color: #555; font-size: 14px; }}
    .box {{ background: #f4f7fb; border-left: 4px solid #257de0; padding: 6px 20px; margin: 18px 0; }}
    table.tbl {{ border-collapse: collapse; width: 100%; margin-bottom: 24px; font-size: 13px; }}
    .tbl th, .tbl td {{ border: 1px solid #d5dbe3; padding: 5px 10px; text-align: right; }}
    .tbl th {{ background-color: #eef2f7; }}
    .tbl td:first-child, .tbl th:first-child,
    .tbl td:nth-child(2), .tbl th:nth-child(2) {{ text-align: left; }}
    img {{ max-width: 100%; border: 1px solid #ddd; margin: 8px 0 28px; }}
  </style>
</head>
<body>
  <h1>SP-buy Trust &amp; Safety Business Analytics (Joshua)</h1>
  <p class="meta">
    <strong>Generated at:</strong> {generated_at} &middot;
    <strong>Scope:</strong> {html.escape(scope_label)} &middot;
    <strong>Analysed orders:</strong> {total_matched_orders:,} matched orders,
    {total_fraud_orders:,} fraud ({overall_fraud_pct:.2f}%).
  </p>

  <div class="box">
    <h3>Key findings</h3>
    <p><b>Q1 Payment &amp; collection channel risk</b></p><ul>{li(findings['q1'])}</ul>
    <p><b>Q2 Account tenure &amp; mobile verification</b></p><ul>{li(findings['q2'])}</ul>
    <p><b>Q3 Linked-account rings &amp; repeat fraud</b></p><ul>{li(findings['q3'])}</ul>
  </div>

  <h2>0. RDS ETL Batch Audit Trail</h2>
  {_format_table(batches_df, ints=('id', 'customers_rows', 'orders_rows', 'labels_rows'))}

  <h2>1. Payment Method &amp; Collection Type Risk Matrix</h2>
  {_format_table(q1_df, ints=('total_orders', 'fraud_orders'), dec={'fraud_rate_pct': 2, 'avg_fraud_order_sgd': 2, 'total_fraud_gmv_sgd': 2})}
  {_img_tag(charts['q1'], 'Channel Risk Matrix')}

  <h2>2. Account Tenure &amp; Mobile Verification Vulnerability</h2>
  {_format_table(q2_df, ints=('total_orders', 'fraud_orders'), dec={'fraud_rate_pct': 2, 'avg_order_sgd': 2, 'fraud_gmv_sgd': 2})}
  {_img_tag(charts['q2'], 'Tenure and Verification Risk')}

  <h2>3. Linked-Account Rings &amp; Top Repeat Fraud Customers</h2>
  <h3>3a. Fraud Escalation by Linked Account Tier</h3>
  {_format_table(ring_df, ints=('unique_customers', 'total_orders', 'fraud_orders'), dec={'fraud_rate_pct': 2, 'fraud_gmv_sgd': 2})}
  <h3>3b. Top 15 High-Loss Fraud Customers</h3>
  {_format_table(top_cust_df, ints=('mobile_verified', 'num_associated_customers', 'num_refund_orders_last_50days', 'total_orders', 'fraud_orders'), dec={'fraud_rate_pct': 2, 'total_fraud_gmv_sgd': 2})}
  {_img_tag(charts['q3'], 'Linked Rings and Top Customers')}
</body>
</html>
"""
    html_path.write_text(report_html, encoding="utf-8")
    log.info("Joshua analytics completed. Report saved to %s", html_path.resolve())

    if open_browser:
        open_in_browser(html_path)

    return {
        "batches": batches_df,
        "q1_channel": q1_df,
        "q2_tenure": q2_df,
        "q3_rings": ring_df,
        "q3_top_customers": top_cust_df,
        "findings": findings,
        "scope": {
            "labelled_orders": total_matched_orders,
            "fraud_orders": total_fraud_orders,
            "fraud_rate_pct": round(overall_fraud_pct, 2),
            "batches": batches_list,
        },
        "report_path": str(html_path.resolve()),
        "charts": {k: str(v) for k, v in charts.items()},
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

    print("\n=== KEY FINDINGS ===")
    for key in ("q1", "q2", "q3"):
        for line in res["findings"][key]:
            print("-", line)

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