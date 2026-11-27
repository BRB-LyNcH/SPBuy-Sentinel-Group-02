"""
PBI-24 - Prefect flow for Jayden's business analytics (PBI-23).

Flow "jayden-fraud-analytics" (tasks run in this order):

    check_scope              count labelled orders per batch in RDS (retries if RDS is slow/unreachable)
          |
    run_analytics            Q1 spend profile, Q2 fraud loss vs refunds, Q3 same-day velocity
          |                  (SQL runs inside RDS over the ENTIRE dataset: history + every batch)
    publish_to_prefect       key findings + tables as Prefect artifacts (Prefect UI "Artifacts" tab)
          |
    open_report              the HTML report pops up in your browser (skipped with --no-open)

Everything the analysis needs lives in src/analytics/jayden_analytics.py - no other analytics file.
Results appear in three places: the flow logs (findings), the Prefect UI Artifacts tab, and
reports/jayden/jayden_fraud_report.html (charts for analysts).

Mainly run by hand on your own computer; the ETL flow may also call it:
    from src.analytics.jayden_flow import jayden_analytics_flow
    jayden_analytics_flow(open_browser=False)

Setup (once, only if you want the Prefect UI):
    prefect server start                                        # separate terminal, UI at http://127.0.0.1:4200
    prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api

Run from the repo root:
    python -m src.analytics.jayden_flow               # run once now, then open the report
    python -m src.analytics.jayden_flow --no-open     # run once, no browser
    python -m src.analytics.jayden_flow --serve       # keep running: daily at 08:30 + "Run" button in the UI
"""
from __future__ import annotations

import argparse
from pathlib import Path

from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact, create_table_artifact

from src.analytics import jayden_analytics as ja


@task(name="check_scope", retries=2, retry_delay_seconds=20)
def check_scope() -> dict:
    """Confirm RDS is reachable and show which batches are in scope (the analysis uses all of them)."""
    logger = get_run_logger()
    cov = ja.quick_scope()
    total = int(cov["labelled_orders"].sum())
    logger.info("Scope: %s labels in RDS, fraud rate %.2f%%, batches %s",
                f"{total:,}", 100.0 * cov["fraud_orders"].sum() / total, cov["batch_tag"].astype(str).tolist())
    return {"labelled_orders": total, "batches": cov["batch_tag"].astype(str).tolist()}


@task(name="run_analytics")
def run_analytics(output_dir: str) -> dict:
    """Run the three RDS queries, build charts + HTML report; log every finding."""
    logger = get_run_logger()
    try:
        result = ja.run_jayden_analytics(output_dir=output_dir, open_browser=False)
    except ja.AnalyticsError as exc:
        logger.error("%s", exc)
        raise
    for key, title in (("q1", "Q1 Customer spend profile"), ("q2", "Q2 Where the money goes"), ("q3", "Q3 Same-day velocity")):
        logger.info("%s", title)
        for line in result["findings_by_question"][key]:
            logger.info("  - %s", line)
    for name, key in (("Q1a spend tiers", "q1_tiers"), ("Q1b order vs usual size", "q1_vs"), ("Q2 money flow by country", "q2"),
                      ("Q3 same-day velocity", "q3")):
        logger.info("%s (query result):\n%s", name, result["tables"][key].round(2).to_string(index=False))
    logger.info("%s", result["scope"]["since_previous"]["text"])
    logger.info("Run time %.1fs: %s", result["seconds"], ", ".join(f"{k} {v}s" for k, v in result["timings"].items()))
    logger.info("Report: %s", result["report_path"])
    return result


@task(name="publish_to_prefect")
def publish_to_prefect(result: dict, scope: dict) -> None:
    findings = result["findings_by_question"]
    md = [f"# Jayden's fraud analytics ({result['scope']['labelled_orders']:,} labelled orders with a matching order, batches: {', '.join(scope['batches'])})"]
    for key, title in (("q1", "Q1 Customer spend profile"), ("q2", "Q2 Where the money goes"), ("q3", "Q3 Same-day velocity")):
        md.append(f"\n## {title}\n" + ("\n".join(f"- {x}" for x in findings[key]) or "- Not enough data yet."))
    md.append(f"\nFull charts: `{result['report_path']}`")
    create_markdown_artifact(key="jayden-key-findings", markdown="\n".join(md), description="Key findings")

    tables = result["tables"]
    for key, name, df in (("jayden-q1-spend-tiers", "Q1 fraud by spend tier", tables["q1_tiers"]),
                          ("jayden-q2-money-flow", "Q2 fraud loss vs refunds by country", tables["q2"]),
                          ("jayden-q3-velocity", "Q3 same-day velocity", tables["q3"])):
        rows = df.round(2).astype(object).where(df.notna(), None)
        rows = rows.assign(**{c: rows[c].astype(str) for c in rows.columns if str(df[c].dtype) == "category"})
        create_table_artifact(key=key, table=rows.to_dict("records"), description=name)


@task(name="open_report")
def open_report(report_path: str) -> bool:
    opened = ja.open_in_browser(report_path)
    get_run_logger().info("Report %s: %s", "opened in the browser" if opened else "NOT opened (open it manually)", report_path)
    return opened


@flow(name="jayden-fraud-analytics", log_prints=True)
def jayden_analytics_flow(open_browser: bool = True, output_dir: str = str(ja.REPORT_DIR)) -> str:
    """Run Jayden's three analyses on everything in RDS and return the HTML report path."""
    scope = check_scope()
    result = run_analytics(output_dir)
    publish_to_prefect(result, scope)
    if open_browser:
        open_report(result["report_path"])
    return result["report_path"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Jayden's analytics Prefect flow (PBI-24).")
    parser.add_argument("--serve", action="store_true", help="keep running: daily schedule + Run button in the Prefect UI")
    parser.add_argument("--no-open", action="store_true", help="do not open the HTML report in the browser")
    parser.add_argument("--output-dir", default=str(ja.REPORT_DIR))
    args = parser.parse_args()
    if args.serve:
        jayden_analytics_flow.serve(name="jayden-fraud-analytics", cron="30 8 * * *",
                                    parameters={"open_browser": not args.no_open, "output_dir": args.output_dir})
    else:
        jayden_analytics_flow(open_browser=not args.no_open, output_dir=args.output_dir)
