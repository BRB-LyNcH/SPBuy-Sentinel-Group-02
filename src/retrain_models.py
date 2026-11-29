"""
PBI-20: Automated Model Retraining & MLflow Logging Orchestrator.

Invokes all team model training modules in `src/models/` (`joshua_models`, `zin_models`,
`jayden_models`) on combined historical (`_base`) and newly arrived (`_XXX`) data,
logs experiments with consistent `batch_tag` traceability to the team MLflow server,
reports any module failures clearly, and verifies logged artifacts and metrics.

Which models are retrained
    By default ONLY the two champion models: the MLflow registry aliases "champion" and "challenger"
    (falling back to the pinned pair when MLflow/registry is not usable) - see src/etl/champions.py.
    Each is trained with versions=[its version]; no other team module runs. After training, every champion must
    have a run tagged with this batch_tag, owner and version in MLflow, or the retrain fails.

MLflow run naming (done by each module's train_and_log, not here)
    run name  {owner}_{version}_{batch_tag}      e.g. joshua_v2_hgb_etl_02
    tags      owner, version, batch_tag, pbi, diagnosis      params, metrics, and the model at artifact path "model"
    Experiment "spbuy-fraud-detection" (MLFLOW_EXPERIMENT). Registry aliases are never moved by retraining.

Usage:
    # 1. Called from the main ETL pipeline:
    from src.retrain_models import retrain_all_models
    summary = retrain_all_models(batch_tag="etl_01", champions=selection.champions)

    # 2. Standalone CLI (loads combined tables directly from AWS RDS):
    python -m src.retrain_models                                                     # read ALL of RDS, retrain champions, tag retrain_<date>_<time>
    python -m src.retrain_models --batch-tag etl_01                                  # champions from the registry
    python -m src.retrain_models --batch-tag etl_01 --champions joshua:v2_hgb joshua:v3_hgb_tuned
    python -m src.retrain_models --batch-tag etl_01 --all-versions                   # legacy: every module, every version
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextvars
import importlib
import inspect
import logging
import os
import pkgutil
import time
import traceback

import mlflow
from mlflow.tracking import MlflowClient
import pandas as pd
from dotenv import load_dotenv

import src.models as models_pkg
from src.db.load_rds import get_engine
from src.db.read_rds import read_tables
from src.features import build_model_table

logger = logging.getLogger("pbi20_retrain")   # logging is configured in main() / by the caller (Prefect, ETL CLI)

DEFAULT_EXPERIMENT = "spbuy-fraud-detection"


def configure_environment() -> str:
    """Load .env variables and normalize MLFLOW_TRACKING_URI for all team modules."""
    load_dotenv()
    raw_uri = os.getenv("MLFLOW_TRACKING_URI") or os.getenv("MFLOW")
    if not raw_uri:
        raise EnvironmentError(
            "MLFLOW_TRACKING_URI (or MFLOW) is not set. Define it in .env or environment variables."
        )

    # Strip browser UI hash fragments (e.g., '/#/') and export back to os.environ so
    # zin_models and jayden_models (which read os.getenv directly) receive a clean URI.
    clean_uri = raw_uri.split("#")[0].rstrip("/")
    os.environ["MLFLOW_TRACKING_URI"] = clean_uri
    os.environ.setdefault("MLFLOW_EXPERIMENT", DEFAULT_EXPERIMENT)

    mlflow.set_tracking_uri(clean_uri)
    mlflow.set_experiment(os.environ["MLFLOW_EXPERIMENT"])
    return clean_uri


def default_batch_tag() -> str:
    """Tag for a retrain that is not tied to a new data batch (RDS already holds the data)."""
    return time.strftime("retrain_%Y%m%d_%H%M")


def load_combined_data_from_rds(engine=None) -> pd.DataFrame:
    """Load ALL rows (historical _base + every ingested batch) from RDS and build the modelling table.

    Only the columns the cleaning/feature code uses are selected (no batch_tag etc.). How the three tables are
    read is set by env RDS_READ_MODE (src/db/read_rds.py): sequential (default), parallel or stream.
    """
    t0 = time.time()
    engine = engine or get_engine()
    frames, secs = read_tables(engine)      # RDS_READ_MODE: sequential (default) | parallel | stream
    customers, orders, labels = frames["customers"], frames["orders"], frames["labels"]
    logger.info("RDS read mode=%s, seconds per table: %s", os.getenv("RDS_READ_MODE", "sequential"), secs)

    logger.info(
        "Loaded combined RDS data in %.2fs — customers=%d, orders=%d, labels=%d",
        time.time() - t0,
        len(customers),
        len(orders),
        len(labels),
    )

    model_table = build_model_table(customers, orders, labels)
    logger.info(
        "Built combined modeling table: %d rows x %d columns (fraud_rate=%.2f%%)",
        len(model_table),
        model_table.shape[1],
        100.0 * model_table["is_fraud"].mean(),
    )
    return model_table


def discover_team_model_modules() -> list[str]:
    """Automatically discover all team model modules matching `src/models/*_models.py`."""
    modules = []
    for _, module_name, is_pkg in pkgutil.iter_modules(models_pkg.__path__):
        if not is_pkg and module_name.endswith("_models"):
            modules.append(f"{models_pkg.__name__}.{module_name}")
    return sorted(modules)


def _champion_plan(champions) -> dict[str, list[str]]:
    """[(owner, version) | Champion ...] -> {module path: [versions]} in a stable order."""
    plan: dict[str, list[str]] = {}
    for c in champions:
        owner, version = (c.owner, c.version) if hasattr(c, "owner") else tuple(c)
        plan.setdefault(f"{models_pkg.__name__}.{owner}_models", []).append(version)
    return plan


def retrain_all_models(
    batch_tag: str,
    combined_table: pd.DataFrame | None = None,
    use_best_version_only: bool = True,
    champions=None,
    engine=None,
    parallel: bool | None = None,
) -> dict:
    """Retrain all team models on combined old + new data and verify MLflow experiment logs.

    Args:
        batch_tag: Identifier for the incoming data batch (e.g., 'etl_01') used to name/tag runs.
        combined_table: Optional pre-built DataFrame from `build_model_table()`. If omitted,
            tables are read directly from AWS RDS.
        use_best_version_only: Legacy mode (only when `champions` is None). When True, restricts modules
            that define `BEST_VERSION` and accept `versions` to `[BEST_VERSION]`.
        champions: the models to retrain, as Champion objects (src.etl.champions) or (owner, version) pairs.
            When given, ONLY these run and each must appear in MLflow afterwards.
        engine: optional SQLAlchemy engine to reuse for reading RDS.
        parallel: train the champions at the same time, one thread each (default: on; env RETRAIN_PARALLEL=0 or
            --sequential turns it off). Only applies when `champions` is given.
    """
    overall_start = time.time()
    tracking_uri = configure_environment()
    logger.info("Starting PBI-20 retraining | batch_tag='%s' | MLflow='%s'", batch_tag, tracking_uri)

    if combined_table is None:
        combined_table = load_combined_data_from_rds(engine)

    plan = _champion_plan(champions) if champions else None
    module_paths = sorted(plan) if plan else discover_team_model_modules()
    if not module_paths:
        raise RuntimeError("No team model modules (*_models.py) found under src/models/.")

    logger.info("Discovered %d team model module(s): %s", len(module_paths), module_paths)

    summary = {
        "batch_tag": batch_tag,
        "total_rows": len(combined_table),
        "champions": [f"{m.rsplit('.', 1)[-1].replace('_models', '')}:{v}" for m, vs in (plan or {}).items() for v in vs],
        "succeeded": [],
        "failed": [],
    }

    if plan:
        jobs = [(m, [v]) for m in module_paths for v in plan[m]]          # one job per champion version
    else:
        jobs = [(m, None) for m in module_paths]
    if parallel is None:
        parallel = os.getenv("RETRAIN_PARALLEL", "1").strip().lower() not in ("0", "false", "no")
    parallel = bool(parallel and plan and len(jobs) > 1)

    def run_job(mod_path: str, versions):
        mod_start = time.time()
        label = f"{mod_path}{versions or ''}"
        logger.info(">>> Invoking %s (batch_tag='%s')", label, batch_tag)
        # parallel jobs get their own copy, in case a module changes the table in place
        table = combined_table.copy() if parallel else combined_table
        try:
            mod = importlib.import_module(mod_path)
            if not hasattr(mod, "train_and_log"):
                raise AttributeError(f"Module '{mod_path}' does not expose train_and_log().")

            sig = inspect.signature(mod.train_and_log)
            best_version = getattr(mod, "BEST_VERSION", None)

            if versions:
                if "versions" not in sig.parameters:
                    raise TypeError(f"{mod_path}.train_and_log has no 'versions' parameter, cannot train just the champion")
                metrics_by_ver = mod.train_and_log(table, batch_tag=batch_tag, versions=versions)
            elif use_best_version_only and "versions" in sig.parameters and best_version is not None:
                logger.info("    Training BEST_VERSION=['%s'] for %s", best_version, mod_path)
                metrics_by_ver = mod.train_and_log(table, batch_tag=batch_tag, versions=[best_version])
            else:
                metrics_by_ver = mod.train_and_log(table, batch_tag=batch_tag)

            # Handle modules if return_models=True was ever defaulted
            if isinstance(metrics_by_ver, tuple):
                metrics_by_ver = metrics_by_ver[0]

            elapsed = time.time() - mod_start
            logger.info("<<< Completed %s in %.2fs | versions=%s", label, elapsed, list(metrics_by_ver.keys()))
            return True, {
                "module": mod_path,
                "versions": list(metrics_by_ver.keys()),
                "metrics": metrics_by_ver,
                "seconds": round(elapsed, 2),
            }
        except Exception as exc:
            elapsed = time.time() - mod_start
            tb_str = traceback.format_exc()
            logger.error("!!! TRAINING FAILURE in %s after %.2fs (%s: %s)\n%s",
                         label, elapsed, type(exc).__name__, exc, tb_str)
            return False, {
                "module": mod_path,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": tb_str,
                "seconds": round(elapsed, 2),
            }

    if parallel:
        logger.info("Training %d champion(s) in parallel", len(jobs))
        with cf.ThreadPoolExecutor(max_workers=len(jobs), thread_name_prefix="train") as pool:
            # each thread runs inside a copy of the caller's context, so Prefect (if running us) still captures
            # the logs and prints these threads produce
            futs = [pool.submit(contextvars.copy_context().run, run_job, m, v) for m, v in jobs]
            outcomes = [f.result() for f in futs]
    else:
        outcomes = [run_job(m, v) for m, v in jobs]
    for ok, entry in outcomes:
        summary["succeeded" if ok else "failed"].append(entry)

    if summary["succeeded"]:
        expected = [tuple(x.split(":", 1)) for x in summary["champions"]] if plan else None
        verified_runs = verify_mlflow_logging(batch_tag=batch_tag, expected=expected)
        summary["verified_run_count"] = len(verified_runs)

    total_elapsed = time.time() - overall_start
    summary["total_seconds"] = round(total_elapsed, 2)
    logger.info(
        "PBI-20 complete in %.2fs | succeeded=%d | failed=%d",
        total_elapsed,
        len(summary["succeeded"]),
        len(summary["failed"]),
    )

    if summary["failed"]:
        details = "; ".join(
            f"{item['module']} ({item['error_type']}: {item['error']})"
            for item in summary["failed"]
        )
        raise RuntimeError(
            f"PBI-20 retraining failed for {len(summary['failed'])} module(s): {details}"
        )

    return summary


def verify_mlflow_logging(batch_tag: str, expected: list[tuple[str, str]] | None = None) -> pd.DataFrame:
    """Verify runs for `batch_tag` exist in MLflow with metrics and model artifacts.

    expected: [(owner, version), ...] that must each have a run with this batch_tag. This also catches a version
    name that a module silently skipped (zero models trained but no exception).
    """
    client = MlflowClient()
    exp_name = os.getenv("MLFLOW_EXPERIMENT", DEFAULT_EXPERIMENT)
    exp = client.get_experiment_by_name(exp_name)
    if exp is None:
        raise RuntimeError(f"MLflow experiment '{exp_name}' was not found on the tracking server.")

    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string=f"tags.batch_tag = '{batch_tag}'",
        order_by=["metrics.pr_auc DESC"],
    )

    if runs.empty:
        raise RuntimeError(
            f"MLflow verification failed: 0 runs found matching tags.batch_tag = '{batch_tag}'."
        )

    if expected:
        if "tags.owner" not in runs.columns or "tags.version" not in runs.columns:
            raise RuntimeError("MLflow verification failed: runs for this batch_tag have no owner/version tags.")
        have = set(zip(runs["tags.owner"].astype(str), runs["tags.version"].astype(str)))
        absent = [f"{o}:{v}" for o, v in expected if (o, v) not in have]
        if absent:
            raise RuntimeError(f"MLflow verification failed: no run for {absent} with tags.batch_tag = '{batch_tag}'.")

    missing_artifacts = runs[runs["artifact_uri"].isna() | (runs["artifact_uri"] == "")]
    if not missing_artifacts.empty:
        raise RuntimeError(
            f"MLflow verification failed: {len(missing_artifacts)} run(s) have no artifact_uri."
        )

    display_cols = [
        col for col in [
            "tags.mlflow.runName",
            "tags.owner",
            "tags.version",
            "tags.batch_tag",
            "status",
            "metrics.pr_auc",
            "metrics.roc_auc",
            "metrics.f1",
            "metrics.train_seconds",
        ]
        if col in runs.columns
    ]
    logger.info(
        "Verified %d MLflow run(s) for batch_tag='%s':\n%s",
        len(runs),
        batch_tag,
        runs[display_cols].to_string(index=False),
    )
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PBI-20: Retrain all team fraud models on combined RDS data and verify MLflow logs."
    )
    parser.add_argument(
        "--batch-tag",
        default=None,
        help="Identifier for MLflow run names and tags (e.g. etl_01). Default: retrain_<date>_<time>.",
    )
    parser.add_argument(
        "--all-versions",
        action="store_true",
        help="Legacy: train all versions across every module (no champions).",
    )
    parser.add_argument(
        "--champions",
        nargs="+",
        metavar="OWNER:VERSION",
        default=None,
        help="Models to retrain, e.g. joshua:v2_hgb joshua:v3_hgb_tuned (default: MLflow registry aliases, else pinned).",
    )
    parser.add_argument("--sequential", action="store_true", help="Train the champions one after another instead of at the same time.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")

    champions = None
    if not args.all_versions:
        from src.etl.champions import resolve_champions

        champions = resolve_champions(args.champions).champions
    retrain_all_models(
        batch_tag=args.batch_tag or default_batch_tag(),
        use_best_version_only=not args.all_versions,
        champions=champions,
        parallel=False if args.sequential else None,
    )


if __name__ == "__main__":
    main()