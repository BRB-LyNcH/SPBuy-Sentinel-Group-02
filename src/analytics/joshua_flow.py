"""
PBI-24 - Prefect flow for Joshua's business analytics (PBI-23).

Flow "joshua-fraud-analytics" (tasks run in this order):

    check_scope              count labelled orders per batch in RDS (retries if RDS is slow/unreachable)
          |
    run_analytics            Q1 channel risk, Q2 account tenure x mobile verification, Q3 linked rings + top customers
          |                  (SQL runs inside RDS over the ENTIRE dataset: history + every batch)
    publish_to_prefect       key findings + tables as Prefect artifacts (Prefect UI "Artifacts" tab)
          |
    open_report              the HTML report pops up in your browser (skipped with --no-open)

Everything the analysis needs lives in src/analytics/joshua_analytics.py - no other analytics file.
Results appear in three places: the flow logs (findings and tables), the Prefect UI Artifacts tab,
and reports/joshua/trust_safety_report.html (charts for analysts).

Mainly run by hand on your own computer; the ETL flow may also call it:
    from src.analytics.joshua_flow import joshua_analytics_flow
    joshua_analytics_flow(open_browser=False)

Setup (once, only if you want the Prefect UI):
    prefect server start                                        # separate terminal, UI at http://127.0.0.1:4200
    prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api

Run from the repo root:
    python -m src.analytics.joshua_flow                  # run once now, then open the report
    python -m src.analytics.joshua_flow --no-open        # run once, no browser
    python -m src.analytics.joshua_flow --batch-tag etl_02   # only rows written by one batch
    python -m src.analytics.joshua_flow --serve          # keep running: daily at 08:15 + "Run" button in the UI
"""
from __future__ import annotations

import argparse
import json

import pandas as pd
from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact, create_table_artifact

from src.analytics import joshua_analytics as ja

MIN_GROUP_ORDERS = 300   # ignore tiny groups when ranking: their fraud rate is mostly noise


def _records(frame: pd.DataFrame) -> list[dict]:
    """DataFrame -> plain JSON-safe dicts (MySQL returns Decimal/NULL values that Prefect cannot store as-is)."""
    out = frame.copy()
    for col in out.columns:
        try:
            out[col] = pd.to_numeric(out[col])
        except (ValueError, TypeError):
            out[col] = out[col].astype(str)
    return json.loads(out.round(2).to_json(orient="records"))


def summarise(result: dict) -> dict[str, list[str]]:
    """Plain-language findings per question, written from the CURRENT tables so they update every run."""
    out: dict[str, list[str]] = {"q1": [], "q2": [], "q3": []}

    q1 = result["q1_channel"]
    if not q1.empty:
        top = q1.sort_values("total_fraud_gmv_sgd", ascending=False).iloc[0]
        out["q1"].append(
            f"Largest fraud exposure: {top['payment_method']} / {top['collect_type']} - "
            f"SGD {top['total_fraud_gmv_sgd']:,.0f} across {int(top['fraud_orders']):,} fraud orders "
            f"({top['fraud_rate_pct']:.1f}% fraud rate)."
        )
        riskiest = q1.sort_values("fraud_rate_pct", ascending=False).iloc[0]
        out["q1"].append(
            f"Highest fraud rate (at least 20 orders): {riskiest['payment_method']} / "
            f"{riskiest['collect_type']} at {riskiest['fraud_rate_pct']:.1f}%."
        )

    q2 = result["q2_tenure"]
    big = q2[q2["total_orders"] >= MIN_GROUP_ORDERS] if not q2.empty else q2
    if not big.empty:
        top = big.sort_values("fraud_rate_pct", ascending=False).iloc[0]
        out["q2"].append(
            f"Riskiest account profile (at least {MIN_GROUP_ORDERS} orders): {top['tenure_cohort']} and "
            f"{top['verification_status']} - {top['fraud_rate_pct']:.1f}% fraud over {int(top['total_orders']):,} orders."
        )
    if not q2.empty:
        by_ver = q2.groupby("verification_status").apply(
            lambda d: 100 * d["fraud_orders"].sum() / d["total_orders"].sum(), include_groups=False
        )
        if {"Verified", "Unverified"} <= set(by_ver.index):
            out["q2"].append(
                f"Mobile verification: {by_ver['Verified']:.1f}% fraud when verified vs "
                f"{by_ver['Unverified']:.1f}% when not."
            )

    rings, top_c = result["q3_rings"], result["q3_top_customers"]
    if not rings.empty:
        lo, hi = rings.iloc[0], rings.iloc[-1]
        out["q3"].append(
            f"Linked-account rings escalate fraud: {lo['linked_ring_tier']} {lo['fraud_rate_pct']:.1f}% "
            f"vs {hi['linked_ring_tier']} {hi['fraud_rate_pct']:.1f}%."
        )
    if not top_c.empty:
        c = top_c.iloc[0]
        out["q3"].append(
            f"Worst customer by fraud value: {c['country_code']}-{str(c['customer_id'])[:8]} with "
            f"{int(c['fraud_orders'])} fraud orders worth SGD {c['total_fraud_gmv_sgd']:,.0f}."
        )
    return out


@task(name="check_scope", retries=2, retry_delay_seconds=20)
def check_scope() -> dict:
    """Confirm RDS is reachable and show which batches are in scope."""
    logger = get_run_logger()
    cov = ja.quick_scope()
    total = int(cov["labelled_orders"].sum())
    fraud = int(cov["fraud_orders"].sum())
    batches = cov["batch_tag"].astype(str).tolist()
    logger.info(
        "Scope: %s labels in RDS, fraud rate %.2f%%, batches %s",
        f"{total:,}",
        100.0 * fraud / max(total, 1),
        batches,
    )
    return {"labelled_orders": total, "batches": batches}


@task(name="run_analytics")
def run_analytics(batch_tag: str | None, output_dir: str) -> dict:
    """Run the three RDS queries, build charts + HTML report, log every finding and table."""
    logger = get_run_logger()
    try:
        result = ja.run_joshua_analytics(batch_tag=batch_tag, output_dir=output_dir, open_browser=False)
    except ja.AnalyticsError as exc:
        logger.error("%s", exc)
        raise
    findings = summarise(result)
    for key, title in (
        ("q1", "Q1 Channel risk"),
        ("q2", "Q2 Account tenure and verification"),
        ("q3", "Q3 Linked rings and top customers"),
    ):
        logger.info("%s", title)
        for line in findings[key]:
            logger.info("  - %s", line)
    for name, key in (
        ("Q1 channel risk (top 10)", "q1_channel"),
        ("Q2 tenure x verification", "q2_tenure"),
        ("Q3a linked rings", "q3_rings"),
        ("Q3b top customers", "q3_top_customers"),
    ):
        logger.info("%s (query result):\n%s", name, result[key].head(10).to_string(index=False))
    logger.info("Report: %s", result["report_path"])
    result["findings"] = findings
    return result


@task(name="publish_to_prefect")
def publish_to_prefect(result: dict, scope: dict) -> None:
    findings = result["findings"]
    md = [
        f"# Joshua's fraud analytics ({scope['labelled_orders']:,} labelled orders, batches: {', '.join(scope['batches'])})"
    ]
    for key, title in (
        ("q1", "Q1 Channel risk"),
        ("q2", "Q2 Account tenure and verification"),
        ("q3", "Q3 Linked rings and top customers"),
    ):
        md.append(f"\n## {title}\n" + ("\n".join(f"- {x}" for x in findings[key]) or "- Not enough data yet."))
    md.append(f"\nFull charts: `{result['report_path']}`")
    create_markdown_artifact(key="joshua-key-findings", markdown="\n".join(md), description="Key findings")

    for key, name, frame in (
        ("joshua-q1-channel-risk", "Q1 channel risk", result["q1_channel"].head(15)),
        ("joshua-q2-tenure-verification", "Q2 account tenure x mobile verification", result["q2_tenure"]),
        ("joshua-q3-linked-rings", "Q3a linked-account rings", result["q3_rings"]),
        ("joshua-q3-top-customers", "Q3b top fraud customers", result["q3_top_customers"]),
    ):
        rows = frame.copy()
        if "customer_id" in rows:
            rows["customer_id"] = rows["customer_id"].astype(str).str[:12] + "..."
        create_table_artifact(key=key, table=_records(rows), description=name)


@task(name="open_report")
def open_report(report_path: str) -> bool:
    opened = ja.open_in_browser(report_path)
    get_run_logger().info(
        "Report %s: %s", "opened in the browser" if opened else "NOT opened (open it manually)", report_path
    )
    return opened


@flow(name="joshua-fraud-analytics", log_prints=True)
def joshua_analytics_flow(
    batch_tag: str | None = None,
    open_browser: bool = True,
    output_dir: str = str(ja.REPORT_DIR),
) -> str:
    """Run Joshua's three analyses on everything in RDS and return the HTML report path."""
    scope = check_scope()
    result = run_analytics(batch_tag, output_dir)
    publish_to_prefect(result, scope)
    if open_browser:
        open_report(result["report_path"])
    return result["report_path"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Joshua's analytics Prefect flow (PBI-24).")
    parser.add_argument("--serve", action="store_true", help="keep running: daily schedule + Run button in the Prefect UI")
    parser.add_argument("--no-open", action="store_true", help="do not open the HTML report in the browser")
    parser.add_argument("--batch-tag", default=None, help="only rows written by this batch (default: all batches)")
    parser.add_argument("--output-dir", default=str(ja.REPORT_DIR))
    args = parser.parse_args()
    if args.serve:
        joshua_analytics_flow.serve(
            name="joshua-fraud-analytics",
            cron="15 8 * * *",
            parameters={
                "batch_tag": args.batch_tag,
                "open_browser": not args.no_open,
                "output_dir": args.output_dir,
            },
        )
    else:
        joshua_analytics_flow(batch_tag=args.batch_tag, open_browser=not args.no_open, output_dir=args.output_dir)