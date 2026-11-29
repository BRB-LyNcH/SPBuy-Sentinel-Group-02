"""
Main ETL pipeline - hands-off from the moment the three URLs arrive.

    URLs -> fetch (PBI-17) -> transform (PBI-18) -> load RDS (PBI-19) -> retrain the 2 champions (PBI-20)

Budget: the whole run should finish within 180 s. Every stage logs its time and the running total; a run
over budget logs a WARNING (or fails with --strict-budget). Nobody types a batch tag: it is derived from the
URLs (see src/etl/fetch.py) unless --batch-tag is given.

Safety rules
  * any fetch problem -> nothing is transformed, loaded or trained; every problem is listed at once
  * transform validation fails -> nothing reaches RDS
  * a batch_tag already in etl_batches is REFUSED (so a re-sent batch cannot silently re-load or re-train);
    use --force to run it again on purpose (loads are idempotent upserts; retrain adds a duplicate-named run)
  * after loading, row counts for the tag are read back from RDS
  * champions come from the MLflow registry aliases, else the pinned pair (src/etl/champions.py)
  * after retraining, each champion must have a run for this batch_tag in MLflow
  * MLflow down at retrain time: the data is already loaded; the run fails loudly and
    `--only-retrain` repeats just that stage (it also works any time, to retrain on everything already in RDS)
  * the champion lookup and the RDS connection setup run in the background while the data is fetched/loaded,
    and the two champions are trained at the same time (see src/retrain_models.py), to fit the 180 s budget

Run from the repo root (needs .env with DB_* and MLFLOW_TRACKING_URI):

  # full run from URLs (tag derived automatically)
  python -m src.etl.etl_pipeline \\
      --customers-url https://host/customers_etl_02.csv \\
      --orders-url    https://host/orders_etl_02.csv \\
      --labels-url    https://host/labels_etl_02.csv

  # same, tag given explicitly / forcing a repeat
  python -m src.etl.etl_pipeline --customers-url ... --orders-url ... --labels-url ... --batch-tag etl_02 [--force]

  # replay already-downloaded files data/raw/{customers,orders,labels}_etl_02.csv (no download)
  python -m src.etl.etl_pipeline --suffix etl_02

  # check everything but touch neither RDS nor MLflow
  python -m src.etl.etl_pipeline --suffix etl_02 --dry-run

  # data already in RDS: skip the data input, read ALL of RDS and retrain the champions (tag: retrain_<date>_<time>)
  python -m src.etl.etl_pipeline --only-retrain
  python -m src.etl.etl_pipeline --from-rds --batch-tag etl_02        # same, with your own tag (alias of --only-retrain)

  # retrain EVERY team model (all versions of all src/models/*_models.py) instead of only the 2 champions
  python -m src.etl.etl_pipeline --suffix etl_02 --all-models
  python -m src.etl.etl_pipeline --only-retrain --all-models

  # skip retraining / pick the models by hand / fail if over 180 s
  python -m src.etl.etl_pipeline --suffix etl_02 --skip-retrain
  python -m src.etl.etl_pipeline --suffix etl_02 --champions joshua:v2_hgb joshua:v3_hgb_tuned
  python -m src.etl.etl_pipeline --suffix etl_02 --strict-budget

  # via Prefect (server/UI, retries, artifacts): see src/etl/etl_flow.py
"""
from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from src.cleaning import load_raw

log = logging.getLogger("etl")

BUDGET_SECONDS = 180
STAGES = ("ingest", "transform", "guard", "load", "verify_load", "champions", "retrain")


class ETLStageError(RuntimeError):
    """A stage failed. .stage says which; .cause is the underlying exception."""

    def __init__(self, stage: str, cause: BaseException):
        self.stage, self.cause = stage, cause
        super().__init__(f"ETL stopped at stage '{stage}': {type(cause).__name__}: {cause}")


@dataclass
class ETLResult:
    batch_tag: str
    status: str = "running"                       # success | dry-run | failed
    stage_seconds: dict[str, float] = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    champions: list[str] = field(default_factory=list)
    champion_source: str = ""
    warnings: list[str] = field(default_factory=list)
    total_seconds: float = 0.0
    within_budget: bool = True

    def table(self) -> str:
        rows = [f"| {s} | {t:.1f} |" for s, t in self.stage_seconds.items()]
        return "| stage | seconds |\n|---|---|\n" + "\n".join(rows) + f"\n| **total** | **{self.total_seconds:.1f}** |"


class _Clock:
    """Times each stage and logs against the budget."""

    def __init__(self, result: ETLResult, budget: float):
        self.r, self.budget, self.t0 = result, budget, time.time()

    def run(self, stage: str, fn, *a, **kw):
        t = time.time()
        try:
            out = fn(*a, **kw)
        except ETLStageError:
            raise
        except BaseException as exc:  # noqa: BLE001
            self.r.stage_seconds[stage] = round(time.time() - t, 1)
            raise ETLStageError(stage, exc) from exc
        dt = time.time() - t
        self.r.stage_seconds[stage] = round(dt, 1)
        total = time.time() - self.t0
        log.info("[%-11s] %6.1fs   (total %.1fs / %ds)", stage, dt, total, self.budget)
        return out


# ---------------------------------------------------------------------------
# Stage helpers (also used by etl_flow.py, one Prefect task each)
# ---------------------------------------------------------------------------
def ingest(customers_url=None, orders_url=None, labels_url=None, batch_tag=None, suffix=None, data_dir="data/raw"):
    """URLs -> raw frames (and files in data_dir), or replay data_dir/*_<suffix>.csv. Returns (tag, c, o, l, info)."""
    if suffix and not (customers_url or orders_url or labels_url):
        tag = batch_tag or suffix
        c, o, l = load_raw(data_dir, suffix=suffix)
        return tag, c, o, l, {"source": f"files {data_dir}/*_{suffix}.csv", "megabytes": 0.0}
    from src.etl.fetch import fetch_batch
    b = fetch_batch(customers_url, orders_url, labels_url, batch_tag=batch_tag, dest_dir=data_dir)
    return b.batch_tag, b.customers, b.orders, b.labels, {"source": "urls", "megabytes": b.megabytes, "files": {k: str(v) for k, v in b.files.items()}}


def transform(c, o, l, batch_tag):
    from src.etl.transform import transform_batch
    return transform_batch(c, o, l, batch_tag=batch_tag, strict=True)


def tag_is_loaded(engine, batch_tag: str) -> int:
    """How many times this tag is already in etl_batches."""
    from sqlalchemy import text
    with engine.connect() as conn:
        return int(conn.execute(text("SELECT COUNT(*) FROM etl_batches WHERE batch_tag = :b"), {"b": batch_tag}).scalar() or 0)


def load(result, engine):
    from src.db.load_rds import load_tables
    return load_tables(result.customers, result.orders, result.labels, batch_tag=result.batch_tag, engine=engine)


def verify_loaded(engine, batch_tag: str, expected: dict) -> dict:
    """Read the batch back from RDS. Zero rows in any table = failure; fewer than loaded = warning (rows that
    already existed under another tag keep it, which is normal for repeated keys)."""
    from sqlalchemy import text
    found = {}
    with engine.connect() as conn:
        for t in ("customers", "orders", "labels"):
            found[t] = int(conn.execute(text(f"SELECT COUNT(*) FROM {t} WHERE batch_tag = :b"), {"b": batch_tag}).scalar() or 0)
    empty = [t for t, n in found.items() if n == 0 and expected.get(t)]
    if empty:
        raise RuntimeError(f"batch '{batch_tag}' is not queryable in RDS: no rows for {empty}")
    short = {t: (found[t], expected[t]) for t in found if found[t] < expected.get(t, 0)}
    if short:
        log.warning("batch '%s': fewer rows tagged in RDS than loaded (found, loaded) = %s - keys already present from earlier batches", batch_tag, short)
    return found


def retrain(batch_tag: str, champions, engine=None) -> dict:
    from src.retrain_models import retrain_all_models
    return retrain_all_models(batch_tag=batch_tag, champions=champions, engine=engine)


# ---------------------------------------------------------------------------
# Whole pipeline
# ---------------------------------------------------------------------------
def default_retrain_tag() -> str:
    """Tag for a retrain on the data already in RDS (no new batch): retrain_<date>_<time>."""
    return time.strftime("retrain_%Y%m%d_%H%M")


def _connect_engine():
    """Build the RDS engine and open one connection, so the first real query does not pay the setup cost."""
    from sqlalchemy import text
    engine = _engine()
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    return engine


def run_etl(customers_url=None, orders_url=None, labels_url=None, *, suffix=None, data_dir="data/raw",
            batch_tag=None, force=False, skip_retrain=False, only_retrain=False, dry_run=False,
            champions=None, budget_seconds=BUDGET_SECONDS, strict_budget=False, engine=None) -> ETLResult:
    """only_retrain=True skips fetch/transform/load: it reads ALL of RDS and retrains the champions.
    batch_tag is then optional (default retrain_<date>_<time>)."""
    if only_retrain and skip_retrain:
        raise ValueError("--only-retrain and --skip-retrain together would do nothing")
    if not only_retrain and not suffix and not (customers_url and orders_url and labels_url):
        raise ValueError("give all three URLs (customers, orders, labels), or --suffix to replay saved files")
    if only_retrain:
        batch_tag = batch_tag or default_retrain_tag()
    if champions and not skip_retrain:      # fail fast on a typo, before anything is loaded
        from src.etl.champions import all_models, parse_champions, validate, wants_all
        if wants_all(list(champions)):
            validate(all_models(), expected=None)
        else:
            validate(parse_champions(list(champions)))

    res = ETLResult(batch_tag=batch_tag or suffix or "?")
    clock = _Clock(res, budget_seconds)

    # Work that does not depend on the data runs in the background while the main thread fetches/transforms/loads:
    # the champion lookup (registry round trips, MLflow import) and the RDS connection setup.
    bg = ThreadPoolExecutor(max_workers=2, thread_name_prefix="etl-bg")
    champ_future = None if (skip_retrain or dry_run) else bg.submit(_resolve, champions)
    engine_future = None
    if engine is None and not dry_run:
        engine_future = bg.submit(_connect_engine)

    def finish(status):
        res.status = status
        res.total_seconds = round(time.time() - clock.t0, 1)
        res.within_budget = res.total_seconds <= budget_seconds
        msg = f"ETL {status} for batch '{res.batch_tag}' in {res.total_seconds}s (budget {budget_seconds}s)"
        (log.info if res.within_budget else log.warning)(msg + ("" if res.within_budget else " - OVER BUDGET"))
        if not res.within_budget and strict_budget and status == "success":
            raise ETLStageError("budget", RuntimeError(f"took {res.total_seconds}s, budget is {budget_seconds}s"))
        return res

    try:
        if not only_retrain:
            tag, c, o, l, info = clock.run("ingest", ingest, customers_url, orders_url, labels_url, batch_tag, suffix, data_dir)
            res.batch_tag = tag
            log.info("batch '%s': %s rows customers / %s orders / %s labels (%s)", tag, f"{len(c):,}", f"{len(o):,}", f"{len(l):,}", info["source"])
            tr = clock.run("transform", transform, c, o, l, tag)
            res.counts = {"customers": len(tr.customers), "orders": len(tr.orders), "labels": len(tr.labels), "model_rows": len(tr.table)}
            res.warnings = list(tr.report.get("warnings", [])) if isinstance(tr.report, dict) else []
            del c, o, l

            if dry_run:
                from src.db.load_rds import load_tables
                clock.run("load", load_tables, tr.customers, tr.orders, tr.labels, tag, None, True)
                log.info("dry-run: RDS and MLflow not touched")
                return finish("dry-run")

            engine = engine or clock.run("connect", engine_future.result)
            seen = clock.run("guard", tag_is_loaded, engine, tag)
            if seen and not force:
                raise ETLStageError("guard", RuntimeError(
                    f"batch_tag '{tag}' is already in etl_batches ({seen}x). Same batch sent twice? "
                    "Use --force to run it again on purpose, or --only-retrain to just retrain."))
            if seen:
                res.warnings.append(f"--force: '{tag}' already in etl_batches, adding another audit row")
                log.warning(res.warnings[-1])
            clock.run("load", load, tr, engine)
            res.counts["in_rds"] = clock.run("verify_load", verify_loaded, engine, tag, res.counts)
            del tr
        else:
            if dry_run:
                raise ValueError("--dry-run cannot be combined with --only-retrain")
            res.batch_tag = batch_tag
            log.info("--only-retrain: skipping fetch/transform/load; retraining on ALL data in RDS as '%s'", batch_tag)
            engine = engine or clock.run("connect", engine_future.result)

        if skip_retrain:
            log.info("--skip-retrain: champions not retrained")
            return finish("success")

        sel = clock.run("champions", champ_future.result)       # normally already finished in the background
        res.champions, res.champion_source = [c.label for c in sel.champions], sel.source
        if sel.reason:
            res.warnings.append(sel.reason)
        clock.run("retrain", retrain, res.batch_tag, sel.champions, engine)
        return finish("success")
    except ETLStageError as exc:
        res.status = "failed"
        res.total_seconds = round(time.time() - clock.t0, 1)
        log.error("%s  (after %.1fs)", exc, res.total_seconds)
        exc.result = res
        raise
    finally:
        bg.shutdown(wait=False, cancel_futures=True)


def _resolve(champions):
    from src.etl.champions import resolve_champions
    return resolve_champions(champions)


def _engine():
    from src.db.load_rds import get_engine
    return get_engine()


def main() -> None:
    p = argparse.ArgumentParser(description="Main ETL: URLs -> transform -> RDS -> retrain the champion models.")
    p.add_argument("--customers-url")
    p.add_argument("--orders-url")
    p.add_argument("--labels-url")
    p.add_argument("--batch-tag", help="default: derived from the URLs (or --suffix)")
    p.add_argument("--suffix", help="replay data/raw/*_<suffix>.csv instead of downloading")
    p.add_argument("--data-dir", default="data/raw")
    p.add_argument("--champions", nargs="+", metavar="OWNER:VERSION", help="default: registry aliases, else pinned; 'all' = every model")
    p.add_argument("--all-models", action="store_true",
                   help="retrain EVERY version of every team model (all src/models/*_models.py), not only the champion pair")
    p.add_argument("--force", action="store_true", help="allow a batch_tag that is already loaded")
    p.add_argument("--skip-retrain", action="store_true")
    p.add_argument("--only-retrain", "--from-rds", dest="only_retrain", action="store_true",
                   help="skip fetch/transform/load: read ALL data already in RDS and retrain the champions "
                        "(--batch-tag optional; default retrain_<date>_<time>)")
    p.add_argument("--dry-run", action="store_true", help="fetch + transform + validate only")
    p.add_argument("--budget", type=int, default=BUDGET_SECONDS)
    p.add_argument("--strict-budget", action="store_true", help="exit non-zero when over the budget")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
    if a.all_models:
        if a.champions:
            p.error("use either --all-models or --champions, not both")
        a.champions = ["all"]
    try:
        r = run_etl(a.customers_url, a.orders_url, a.labels_url, suffix=a.suffix, data_dir=a.data_dir, batch_tag=a.batch_tag,
                    force=a.force, skip_retrain=a.skip_retrain, only_retrain=a.only_retrain, dry_run=a.dry_run,
                    champions=a.champions, budget_seconds=a.budget, strict_budget=a.strict_budget)
    except ETLStageError as exc:
        raise SystemExit(1) from exc
    except (ValueError, KeyboardInterrupt) as exc:
        log.error("%s", exc)
        raise SystemExit(2) from exc
    print(r.table())


if __name__ == "__main__":
    main()
