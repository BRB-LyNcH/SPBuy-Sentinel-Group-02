"""
PBI-24 - Prefect flow that refreshes Zin's fraud insights (PBI-23) from the latest RDS data.

Flow "zin-fraud-insights" (tasks run in this order):

    load_latest_data          pull every labelled order from RDS (retries if RDS is slow/unreachable)
          |
          +--> analyse_order_size        Q1  order value / basket size risk
          +--> analyse_timing_workload   Q2  weekday, monthly trend per country, fraud per day
          +--> analyse_past_behaviour    Q3  last-50-day activity, cancel and refund history
          |
    build_report              charts (PNG) + HTML report in reports/zin/
          |
    publish_to_prefect        key findings + tables as Prefect artifacts (visible in the Prefect UI)

Each run re-queries RDS, so after an ETL batch is loaded the next run shows updated insights.
Results appear in three places: the flow logs (findings printed), the Prefect UI "Artifacts" tab
(markdown summary + tables), and reports/zin/zin_fraud_insights.html (charts for analysts).

Setup (once):
    prefect server start                                        # separate terminal, UI at http://127.0.0.1:4200
    prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api

Run from the repo root:
    python -m src.analytics.zin_flow                  # run once now (RDS)
    python -m src.analytics.zin_flow --source csv     # run once on local CSVs (lab off)
    python -m src.analytics.zin_flow --serve          # keep running: daily at 08:00 + "Run" button in the UI
"""

from __future__ import annotations

import argparse

import pandas as pd
from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact, create_table_artifact

from src.analytics import zin_analytics as za


@task(name="load_latest_data", retries=2, retry_delay_seconds=20)
def load_latest_data(source: str) -> pd.DataFrame:
    logger = get_run_logger()
    df = za.load_orders(source)
    logger.info("Loaded %d labelled orders (batches: %s), fraud rate %.2f%%",
                len(df), sorted(df["batch_tag"].dropna().astype(str).unique()), 100 * df["is_fraud"].mean())
    return df


def _log_insights(title: str, result: dict) -> None:
    logger = get_run_logger()
    logger.info("%s", title)
    for line in result["insights"]:
        logger.info("  - %s", line)


@task(name="analyse_order_size")
def analyse_order_size(df: pd.DataFrame) -> dict:
    result = za.q1_order_size(df)
    _log_insights("Q1 Order size risk", result)
    get_run_logger().info("\n%s", result["by_value"].to_string())
    return result


@task(name="analyse_timing_workload")
def analyse_timing_workload(df: pd.DataFrame) -> dict:
    result = za.q2_timing_workload(df)
    _log_insights("Q2 Timing & workload", result)
    get_run_logger().info("\n%s", result["workload"].to_string())
    return result


@task(name="analyse_past_behaviour")
def analyse_past_behaviour(df: pd.DataFrame) -> dict:
    result = za.q3_past_behaviour(df)
    _log_insights("Q3 Past behaviour signals", result)
    get_run_logger().info("\n%s", result["watch_list"].to_string())
    return result


@task(name="build_report")
def build_report(df: pd.DataFrame, q1: dict, q2: dict, q3: dict) -> str:
    za.make_charts(q1, q2, q3, df["is_fraud"].mean())
    path = za.write_report(df, q1, q2, q3)
    get_run_logger().info("Report written to %s", path.resolve())
    return str(path.resolve())


def _table(frame: pd.DataFrame) -> list[dict]:
    """DataFrame -> list of plain dicts for a Prefect table artifact."""
    out = frame.reset_index()
    out.columns = [str(c) for c in out.columns]
    return out.astype(object).where(out.notna(), None).astype(str).to_dict("records")


@task(name="publish_to_prefect")
def publish_to_prefect(df: pd.DataFrame, q1: dict, q2: dict, q3: dict, report_path: str) -> None:
    sections = [("Q1 Order size risk", q1), ("Q2 Timing & workload", q2), ("Q3 Past behaviour signals", q3)]
    md = [f"# Fraud insights for Trust & Safety\n\n{len(df):,} labelled orders from {df.attrs.get('source', 'RDS')}, "
          f"fraud rate {100 * df['is_fraud'].mean():.2f}%.\n"]
    for title, res in sections:
        md.append(f"## {title}\n" + "\n".join(f"- {line}" for line in res["insights"]) + "\n")
    md.append(f"Full report with charts: `{report_path}`")
    create_markdown_artifact(key="zin-fraud-insights", markdown="\n".join(md),
                             description="Key findings for analysts (latest run)")
    create_table_artifact(key="zin-q1-order-value", table=_table(q1["by_value"]),
                          description="Q1 fraud by order value band")
    create_table_artifact(key="zin-q2-workload", table=_table(q2["workload"]),
                          description="Q2 fraud workload per country")
    create_table_artifact(key="zin-q3-watch-list", table=_table(q3["watch_list"]),
                          description="Q3 watch-list rule coverage")


@flow(name="zin-fraud-insights", log_prints=True)
def fraud_insights(source: str = "rds") -> str:
    """Refresh all three analyses from the latest data and publish them for analysts."""
    df = load_latest_data(source)
    q1 = analyse_order_size(df)
    q2 = analyse_timing_workload(df)
    q3 = analyse_past_behaviour(df)
    report = build_report(df, q1, q2, q3)
    publish_to_prefect(df, q1, q2, q3, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Zin's PBI-24 Prefect flow")
    parser.add_argument("--source", choices=["rds", "csv"], default="rds")
    parser.add_argument("--serve", action="store_true",
                        help="keep serving: scheduled daily at 08:00 and runnable from the Prefect UI")
    args = parser.parse_args()
    if args.serve:
        fraud_insights.serve(name="zin-fraud-insights-daily", cron="0 8 * * *",
                             parameters={"source": args.source})
    else:
        fraud_insights(source=args.source)
