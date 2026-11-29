"""
Prefect wrapper around the main ETL (src/etl/etl_pipeline.py): same stages, but each is a Prefect task, so the
run shows up in the Prefect UI with per-stage state, retries, and a summary artifact.

The fetch itself is plain HTTP and does NOT need a Prefect server. The server is only for deployments, the UI
and for triggering runs remotely. Running the flow directly (python -m ...) works without one: Prefect starts a
temporary local server for that run.

Hands-off trigger: start a run of the deployment with the three URLs as parameters. Nothing else is typed.

  # 1. one-off run, right now (no deployment needed)
  python -m src.etl.etl_flow --customers-url https://host/customers_etl_02.csv \\
      --orders-url https://host/orders_etl_02.csv --labels-url https://host/labels_etl_02.csv

  # 2. keep a deployment running (this process stays up and waits for runs; needs PREFECT_API_URL to point at
  #    the team server for runs to show there)
  python -m src.etl.etl_flow --serve

  # 3. trigger that deployment with new URLs (CLI, from any machine that can reach the server)
  prefect deployment run 'spbuy-etl/spbuy-etl' \\
      --param customers_url=https://host/customers_etl_02.csv \\
      --param orders_url=https://host/orders_etl_02.csv \\
      --param labels_url=https://host/labels_etl_02.csv

  # 3b. same from Python (e.g. a webhook handler / Lambda / scheduler that receives the URLs)
  from src.etl.etl_flow import trigger
  trigger("https://host/customers_etl_02.csv", "https://host/orders_etl_02.csv", "https://host/labels_etl_02.csv")

  # 4. data already in RDS: skip the data input, read ALL of RDS and retrain the champions
  python -m src.etl.etl_flow --retrain-only
  prefect deployment run 'spbuy-etl/spbuy-etl' --param retrain_only=true

Other parameters: batch_tag, force, skip_retrain, retrain_only, champions (["joshua:v2_hgb", "joshua:v3_hgb_tuned"],
or ["all"] to retrain every version of every team model; CLI: --all-models).
"""
from __future__ import annotations

import argparse
import faulthandler
import logging
import os

# Show the pipeline's own log lines (retrain, champions, models) in the Prefect run log. Must be set BEFORE prefect
# is imported. Logs from threads without a flow-run context are ignored instead of warning on every line.
os.environ.setdefault("PREFECT_LOGGING_EXTRA_LOGGERS", "pbi20_retrain,etl,src")
os.environ.setdefault("PREFECT_LOGGING_TO_API_WHEN_MISSING_FLOW", "ignore")

# Hang finder: `set ETL_DEBUG_HANG=60` before running, and every 60 s Python prints what EVERY thread is doing
# (the stuck line shows where it is waiting). Off by default.
if os.getenv("ETL_DEBUG_HANG", "").isdigit():
    faulthandler.dump_traceback_later(int(os.environ["ETL_DEBUG_HANG"]), repeat=True)

from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact
from prefect.cache_policies import NO_CACHE

from src.etl import etl_pipeline as P

FLOW_NAME = "spbuy-etl"
DEPLOYMENT_NAME = "spbuy-etl"


# NO_CACHE: tasks pass big DataFrames around; Prefect must not try to hash them.
@task(name="ingest", cache_policy=NO_CACHE)
def t_ingest(customers_url, orders_url, labels_url, batch_tag, suffix, data_dir):
    return P.ingest(customers_url, orders_url, labels_url, batch_tag, suffix, data_dir)


@task(name="transform", cache_policy=NO_CACHE)           # no retries: bad data stays bad
def t_transform(c, o, l, tag):
    return P.transform(c, o, l, tag)


@task(name="check-batch-free", cache_policy=NO_CACHE)
def t_guard(engine, tag):
    return P.tag_is_loaded(engine, tag)


@task(name="load-rds", cache_policy=NO_CACHE, retries=1, retry_delay_seconds=5)   # upsert is idempotent, safe to retry
def t_load(result, engine):
    return P.load(result, engine)


@task(name="verify-load", cache_policy=NO_CACHE)
def t_verify(engine, tag, expected):
    return P.verify_loaded(engine, tag, expected)


@task(name="resolve-champions", cache_policy=NO_CACHE)
def t_champions(override):
    from src.etl.champions import resolve_champions
    return resolve_champions(override)


@task(name="retrain-champions", cache_policy=NO_CACHE, retries=1, retry_delay_seconds=10)
def t_retrain(tag, champions, engine):
    # Hang finder, OFF by default: `set ETL_RETRAIN_DUMP_AFTER=100` prints what every thread is doing once after 100 s.
    dump_after = os.getenv("ETL_RETRAIN_DUMP_AFTER", "")
    if dump_after.isdigit():
        faulthandler.dump_traceback_later(int(dump_after), repeat=False)
    try:
        return P.retrain(tag, champions, engine)
    finally:
        if dump_after.isdigit():
            faulthandler.cancel_dump_traceback_later()


@flow(name=FLOW_NAME, log_prints=True)
def etl_flow(customers_url: str | None = None, orders_url: str | None = None, labels_url: str | None = None,
             batch_tag: str | None = None, suffix: str | None = None, data_dir: str = "data/raw",
             force: bool = False, skip_retrain: bool = False, retrain_only: bool = False,
             champions: list[str] | None = None, budget_seconds: int = P.BUDGET_SECONDS) -> dict:
    """URLs -> fetch -> transform -> load RDS -> retrain the two champions, within the time budget.

    retrain_only=True skips the data input: it reads ALL data already in RDS and retrains the champions
    (batch_tag optional, default retrain_<date>_<time>)."""
    import time
    log = get_run_logger()
    t0 = time.time()
    stage: dict[str, float] = {}

    def timed(name, value, t_start):
        stage[name] = round(time.time() - t_start, 1)
        log.info("[%s] %.1fs (total %.1fs / %ds)", name, stage[name], time.time() - t0, budget_seconds)
        return value

    if retrain_only and skip_retrain:
        raise ValueError("retrain_only and skip_retrain together would do nothing")
    if not retrain_only and not suffix and not (customers_url and orders_url and labels_url):
        raise ValueError("give all three URLs (customers_url, orders_url, labels_url), or suffix to replay saved files")

    # champion lookup does not depend on the data: start it now, collect it when it is needed
    champ_future = None if skip_retrain else t_champions.submit(champions)
    engine = P._engine()
    counts, in_rds = {}, {}

    if retrain_only:
        tag = batch_tag or P.default_retrain_tag()
        log.info("retrain_only: skipping fetch/transform/load; retraining on ALL data in RDS as '%s'", tag)
    else:
        t = time.time()
        tag, c, o, l, info = timed("ingest", t_ingest(customers_url, orders_url, labels_url, batch_tag, suffix, data_dir), t)
        log.info("batch '%s': %d customers / %d orders / %d labels (%s)", tag, len(c), len(o), len(l), info["source"])

        t = time.time()
        tr = timed("transform", t_transform(c, o, l, tag), t)
        counts = {"customers": len(tr.customers), "orders": len(tr.orders), "labels": len(tr.labels)}
        del c, o, l

        t = time.time()
        seen = timed("guard", t_guard(engine, tag), t)
        if seen and not force:
            raise RuntimeError(f"batch_tag '{tag}' is already loaded ({seen}x). Pass force=True to run it again on purpose.")

        t = time.time()
        timed("load", t_load(tr, engine), t)
        t = time.time()
        in_rds = timed("verify_load", t_verify(engine, tag, counts), t)
        del tr

    sel, retrained = None, False
    if not skip_retrain:
        t = time.time()
        sel = timed("champions", champ_future.result(), t)       # normally already done
        log.info("[retrain] starting: read all RDS rows (~50 s), then train %s in parallel (~110 s)",
                 [x.label for x in sel.champions])
        t = time.time()
        timed("retrain", t_retrain(tag, sel.champions, engine), t)
        retrained = True

    total = round(time.time() - t0, 1)
    ok = total <= budget_seconds
    (log.info if ok else log.warning)("ETL finished in %.1fs (budget %ds)%s", total, budget_seconds, "" if ok else " - OVER BUDGET")

    rows = "\n".join(f"| {k} | {v} |" for k, v in stage.items())
    create_markdown_artifact(
        key="etl-summary",
        description=f"ETL batch {tag}",
        markdown=(f"# ETL batch `{tag}`\n\n- loaded: {counts or 'nothing (retrain only)'}\n- in RDS with this tag: {in_rds or '-'}\n"
                  f"- champions ({sel.source if sel else 'skipped'}): {[x.label for x in sel.champions] if sel else '-'}\n"
                  f"- fallback reason: {sel.reason if sel and sel.reason else '-'}\n"
                  f"- total: **{total}s** of {budget_seconds}s {'OK' if ok else 'OVER BUDGET'}\n\n"
                  f"| stage | seconds |\n|---|---|\n{rows}\n"))
    return {"batch_tag": tag, "counts": counts, "in_rds": in_rds, "stage_seconds": stage, "total_seconds": total,
            "within_budget": ok, "retrained": retrained, "champions": [x.label for x in sel.champions] if sel else []}


def trigger(customers_url: str, orders_url: str, labels_url: str, **extra):
    """Start a run of the served deployment with these URLs (returns immediately with the flow run)."""
    from prefect.deployments import run_deployment
    params = {"customers_url": customers_url, "orders_url": orders_url, "labels_url": labels_url, **extra}
    return run_deployment(name=f"{FLOW_NAME}/{DEPLOYMENT_NAME}", parameters=params, timeout=0)


def main() -> None:
    p = argparse.ArgumentParser(description="Prefect flow for the main ETL.")
    p.add_argument("--serve", action="store_true", help="stay up as the 'spbuy-etl' deployment and wait for triggered runs")
    p.add_argument("--customers-url")
    p.add_argument("--orders-url")
    p.add_argument("--labels-url")
    p.add_argument("--batch-tag")
    p.add_argument("--suffix")
    p.add_argument("--force", action="store_true")
    p.add_argument("--skip-retrain", action="store_true")
    p.add_argument("--retrain-only", "--only-retrain", "--from-rds", dest="retrain_only", action="store_true",
                   help="skip the data input: read ALL data already in RDS and retrain the champions")
    p.add_argument("--champions", nargs="+", metavar="OWNER:VERSION")
    p.add_argument("--all-models", action="store_true",
                   help="retrain EVERY version of every team model, not only the champion pair")
    a = p.parse_args()
    if a.all_models:
        if a.champions:
            p.error("use either --all-models or --champions, not both")
        a.champions = ["all"]
    logging.basicConfig(level=logging.INFO)
    if a.serve:
        etl_flow.serve(name=DEPLOYMENT_NAME)
        return
    etl_flow(a.customers_url, a.orders_url, a.labels_url, batch_tag=a.batch_tag, suffix=a.suffix, force=a.force,
             skip_retrain=a.skip_retrain, retrain_only=a.retrain_only, champions=a.champions)


if __name__ == "__main__":
    main()
