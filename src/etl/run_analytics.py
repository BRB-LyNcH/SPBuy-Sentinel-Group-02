"""
Run every member's business-analytics module over the ENTIRE RDS dataset (history + all batches so far).

    src/analytics/jayden_analytics.py  -> run_jayden_analytics()  -> reports/jayden/
    src/analytics/joshua_analytics.py  -> run_joshua_analytics()  -> reports/joshua/
    src/analytics/zin_analytics.py     -> run_zin_analytics()     -> reports/zin/     (not written yet: reported as "missing")

This is the one entry point the ETL pipeline (PBI-22) and the Prefect flow call after new data has been loaded:

    from src.analytics.run_analytics import run_all_analytics
    summary = run_all_analytics()                      # whole dataset, shared DB engine, sequential
    summary = run_all_analytics(parallel=True)         # one process per member (each opens its own connection)

or from the repo root:

    python -m src.analytics.run_analytics
    python -m src.analytics.run_analytics --owners jayden --parallel -v

Behaviour
---------
* One member's failure never stops the others. Each run ends with a clear OK / FAILED / MISSING line per member
  (error type, message and a hint), a summary table, and reports/index.html linking every report.
* A missing module (owner has not written it yet) is a warning; a crash inside a module is a failure.
  run_all_analytics(raise_on_failure=True) / the CLI exit code (1) make failures visible to the ETL / Prefect.
* batch_tag=None (default) analyses everything in RDS. A tag restricts to rows last written by that batch.

Contract for each analytics module (so a new member only has to follow this):
    src/analytics/<owner>_analytics.py  defining  run_<owner>_analytics(batch_tag=None, output_dir=..., engine=None)
    returning a dict that contains "report_path" (and optionally "findings"), writing into output_dir.

Configuration: DB_* variables via src.db.load_rds.get_engine() (.env).
"""
from __future__ import annotations

import argparse
import html
import importlib
import logging
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

from src.analytics.pull_rds_analytics import run_sql_query
from src.db.load_rds import get_engine

log = logging.getLogger("analytics")

OWNERS = ("jayden", "joshua", "zin")   # add a name here when a new member writes <name>_analytics.py
OUTPUT_ROOT = "reports"


class AnalyticsError(RuntimeError):
    """The analytics run could not start, or (with raise_on_failure) a member's module failed."""


def _hint(exc: BaseException) -> str:
    """A short 'what to try' for the usual failures, shown next to the error in the logs."""
    name, msg = type(exc).__name__, str(exc)
    if isinstance(exc, ModuleNotFoundError):
        return f"missing Python package '{exc.name}': pip install {exc.name} (and add it to requirements.txt)"
    if "OperationalError" in name or "Can't connect" in msg or "timed out" in msg or "Lost connection" in msg:
        return ("cannot reach RDS: check DB_HOST / DB_USER / DB_PASSWORD in .env, that the RDS instance is "
                "running, and that its security group allows this machine")
    if "ProgrammingError" in name or "doesn't exist" in msg or "no such table" in msg or "Unknown column" in msg:
        return "a table or column is missing: run src/db/schema.sql on the database and load a batch first"
    return ""


def run_one_analytics(owner: str, batch_tag: str | None = None, output_root: str | Path = OUTPUT_ROOT,
                      engine: Any = None) -> dict[str, Any]:
    """Run ONE member's module. Never raises: returns a result dict with status ok / failed / missing.

    This is the unit a Prefect @task (or a process pool) wraps, so it takes only plain arguments.
    """
    t0 = time.time()
    res: dict[str, Any] = {"owner": owner, "status": "failed", "seconds": None, "report_path": None,
                           "findings": None, "error": None, "hint": "", "traceback": None}
    module_name, func_name = f"src.analytics.{owner}_analytics", f"run_{owner}_analytics"
    try:
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name == module_name:          # the file itself does not exist (yet)
                res.update(status="missing", error=f"{module_name} not found")
                res["seconds"] = round(time.time() - t0, 1)
                return res
            raise                                 # a dependency of the module is missing -> a real failure
        func = getattr(module, func_name, None)
        if not callable(func):
            raise AttributeError(f"{module_name} does not define {func_name}(batch_tag, output_dir, engine)")
        out = func(batch_tag=batch_tag, output_dir=Path(output_root) / owner, engine=engine) or {}
        res.update(status="ok", report_path=out.get("report_path"), findings=out.get("findings"))
    except Exception as exc:  # noqa: BLE001 - isolate one member's failure from the others
        res.update(error=f"{type(exc).__name__}: {exc}", hint=_hint(exc), traceback=traceback.format_exc())
    res["seconds"] = round(time.time() - t0, 1)
    return res


def _log_result(res: dict[str, Any]) -> None:
    o = res["owner"]
    if res["status"] == "ok":
        log.info("[%s] OK in %ss -> %s", o, res["seconds"], res["report_path"])
    elif res["status"] == "missing":
        log.warning("[%s] MISSING: %s - skipped (write src/analytics/%s_analytics.py to include it)", o, res["error"], o)
    else:
        log.error("[%s] FAILED after %ss: %s%s", o, res["seconds"], res["error"],
                  f"\n    hint: {res['hint']}" if res["hint"] else "")
        if res.get("traceback"):
            log.debug("[%s] traceback:\n%s", o, res["traceback"])


def _preflight(engine: Any) -> int:
    """Fail fast with a clear message if RDS is unreachable; returns the number of labelled orders."""
    try:
        return int(run_sql_query("SELECT COUNT(*) AS n FROM labels", engine=engine).iloc[0]["n"])
    except Exception as exc:  # noqa: BLE001
        hint = _hint(exc)
        raise AnalyticsError(f"RDS pre-check failed ({type(exc).__name__}: {exc})" + (f". Hint: {hint}" if hint else "")) from exc


def write_index(output_root: Path, results: list[dict[str, Any]], scope: str, n_orders: int) -> Path:
    """reports/index.html: one page where the whole team finds every member's latest report."""
    rows = []
    for r in results:
        if r["status"] == "ok" and r["report_path"]:
            rel = os.path.relpath(r["report_path"], output_root).replace(os.sep, "/")
            link = f'<a href="{html.escape(rel)}">open report</a>'
        else:
            link = html.escape(r["error"] or "")
        rows.append(f"<tr><td>{html.escape(r['owner'])}</td><td class=\"{r['status']}\">{r['status'].upper()}</td>"
                    f"<td>{'' if r['seconds'] is None else r['seconds']}</td><td>{link}</td></tr>")
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>SP-buy analytics reports</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;margin:28px auto;max-width:800px;color:#222}}
table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #d5dbe3;padding:6px 12px;text-align:left}}
th{{background:#eef2f7}}.ok{{color:#1e7e34;font-weight:600}}.failed{{color:#c0392b;font-weight:600}}.missing{{color:#b9770e;font-weight:600}}
.meta{{color:#555;font-size:14px}}</style></head><body>
<h1>SP-buy Trust &amp; Safety: analytics reports</h1>
<p class="meta">Generated {datetime.now():%Y-%m-%d %H:%M:%S} &middot; scope: {html.escape(scope)} &middot; {n_orders:,} labelled orders in RDS</p>
<table><tr><th>Member</th><th>Status</th><th>Seconds</th><th>Report / error</th></tr>{''.join(rows)}</table>
</body></html>"""
    path = output_root / "index.html"
    output_root.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path


def run_all_analytics(batch_tag: str | None = None, output_root: str | Path = OUTPUT_ROOT,
                      owners: tuple[str, ...] | list[str] = OWNERS, engine: Any = None, parallel: bool = False,
                      raise_on_failure: bool = False, preflight: bool = True) -> dict[str, Any]:
    """Run the analytics modules of `owners` and return a summary dict.

    engine: shared SQLAlchemy engine (sequential mode). parallel=True starts one process per member; each opens
    its own connection (an engine cannot be shared between processes), so `engine` is only used for the pre-check.
    """
    t0 = time.time()
    root = Path(output_root)
    owners = list(dict.fromkeys(owners))   # drop duplicates, keep order
    scope = f"rows last written by batch '{batch_tag}'" if batch_tag else "entire dataset (all batches loaded so far)"

    try:
        eng = engine or get_engine()
    except SystemExit as exc:               # get_engine() exits with a message when .env is incomplete
        raise AnalyticsError(f"Database configuration incomplete: {exc}") from exc
    n_orders = _preflight(eng) if preflight else 0
    log.info("Analytics for %s: %s labelled orders; members: %s; %s", scope, f"{n_orders:,}", ", ".join(owners),
             "parallel" if parallel else "sequential")
    if preflight and n_orders == 0:
        log.warning("The labels table is empty - reports will show 'no data'. Load a batch first (src.db.load_rds).")

    results: list[dict[str, Any]] = []
    if parallel and len(owners) > 1:
        with ProcessPoolExecutor(max_workers=len(owners)) as pool:
            futures = {o: pool.submit(run_one_analytics, o, batch_tag, str(root), None) for o in owners}
            for o, fut in futures.items():
                try:
                    res = fut.result()
                except Exception as exc:  # noqa: BLE001 - e.g. a worker process died
                    res = {"owner": o, "status": "failed", "seconds": None, "report_path": None, "findings": None,
                           "error": f"{type(exc).__name__}: {exc}", "hint": _hint(exc), "traceback": None}
                _log_result(res)
                results.append(res)
    else:
        for o in owners:
            log.info("[%s] running ...", o)
            res = run_one_analytics(o, batch_tag, root, eng)
            _log_result(res)
            results.append(res)

    counts = {s: sum(r["status"] == s for r in results) for s in ("ok", "failed", "missing")}
    index = write_index(root, results, scope, n_orders)
    summary = {"batch_tag": batch_tag, "scope": scope, "labelled_orders": n_orders, "results": results, **counts,
               "index_path": str(index), "seconds": round(time.time() - t0, 1)}
    log.info("Analytics finished in %ss: %d ok, %d failed, %d missing -> %s", summary["seconds"], counts["ok"],
             counts["failed"], counts["missing"], index)

    if raise_on_failure and counts["failed"]:
        failed = "; ".join(f"{r['owner']} ({r['error']})" for r in results if r["status"] == "failed")
        raise AnalyticsError(f"{counts['failed']} analytics module(s) failed: {failed}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Run all members' business analytics on the RDS data.")
    p.add_argument("--batch-tag", default=None, help="only rows last written by this batch (default: entire dataset)")
    p.add_argument("--output-root", default=OUTPUT_ROOT, help="reports go to <output-root>/<member>/")
    p.add_argument("--owners", nargs="+", default=list(OWNERS), help=f"members to run (default: {' '.join(OWNERS)})")
    p.add_argument("--parallel", action="store_true", help="one process per member")
    p.add_argument("--strict", action="store_true", help="also exit with an error when a member's module is missing")
    p.add_argument("-v", "--verbose", action="store_true", help="show tracebacks of failures")
    a = p.parse_args()
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    try:
        s = run_all_analytics(a.batch_tag, a.output_root, a.owners, parallel=a.parallel)
    except AnalyticsError as exc:
        log.error("%s", exc)
        sys.exit(2)
    print(f"\n{'member':<10}{'status':<10}{'seconds':>8}  report")
    for r in s["results"]:
        print(f"{r['owner']:<10}{r['status']:<10}{'' if r['seconds'] is None else r['seconds']:>8}  {r['report_path'] or r['error'] or ''}")
    print(f"\nIndex: {s['index_path']}")
    sys.exit(1 if s["failed"] or (a.strict and s["missing"]) else 0)


if __name__ == "__main__":
    main()
