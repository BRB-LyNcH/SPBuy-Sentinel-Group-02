"""
PBI-20: Automated Model Retraining & MLflow Logging Orchestrator.

Invokes all team model training modules in `src/models/` (`joshua_models`, `zin_models`,
`jayden_models`) on combined historical (`_base`) and newly arrived (`_XXX`) data,
logs experiments with consistent `batch_tag` traceability to the team MLflow server,
reports any module failures clearly, and verifies logged artifacts and metrics.

Usage:
    # 1. Called from the main ETL pipeline (with an already-built combined table):
    from src.retrain_models import retrain_all_models
    summary = retrain_all_models(batch_tag="etl_01", combined_table=full_table)

    # 2. Standalone CLI execution (loads combined tables directly from AWS RDS):
    python -m src.retrain_models --batch-tag etl_01
    python -m src.retrain_models --batch-tag etl_01 --all-versions
"""

from __future__ import annotations

import argparse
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
from sqlalchemy import create_engine

import src.models as models_pkg
from src.features import build_model_table

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("pbi20_retrain")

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


def get_rds_engine():
    """Create a SQLAlchemy MySQL engine from externalized environment variables."""
    required = ["RDS_HOST", "RDS_USER", "RDS_PASSWORD", "RDS_DB"]
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise EnvironmentError(f"Missing required RDS environment variables: {missing}")

    uri = (
        f"mysql+pymysql://{os.getenv('RDS_USER')}:{os.getenv('RDS_PASSWORD')}"
        f"@{os.getenv('RDS_HOST')}:{os.getenv('RDS_PORT', '3306')}/{os.getenv('RDS_DB')}"
    )
    return create_engine(uri)


def load_combined_data_from_rds() -> pd.DataFrame:
    """Load combined historical (_base) and newly ingested (_XXX) tables from RDS."""
    t0 = time.time()
    engine = get_rds_engine()
    customers = pd.read_sql("SELECT * FROM customers", con=engine)
    orders = pd.read_sql("SELECT * FROM orders", con=engine)
    labels = pd.read_sql("SELECT * FROM labels", con=engine)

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


def retrain_all_models(
    batch_tag: str,
    combined_table: pd.DataFrame | None = None,
    use_best_version_only: bool = True,
) -> dict:
    """Retrain all team models on combined old + new data and verify MLflow experiment logs.

    Args:
        batch_tag: Identifier for the incoming data batch (e.g., 'etl_01') used to name/tag runs.
        combined_table: Optional pre-built DataFrame from `build_model_table()`. If omitted,
            tables are read directly from AWS RDS.
        use_best_version_only: When True, restricts modules that define `BEST_VERSION` and
            accept `versions` (such as `joshua_models`) to `[BEST_VERSION]` to stay within
            the 3-minute ETL budget.
    """
    overall_start = time.time()
    tracking_uri = configure_environment()
    logger.info("Starting PBI-20 retraining | batch_tag='%s' | MLflow='%s'", batch_tag, tracking_uri)

    if combined_table is None:
        combined_table = load_combined_data_from_rds()

    module_paths = discover_team_model_modules()
    if not module_paths:
        raise RuntimeError("No team model modules (*_models.py) found under src/models/.")

    logger.info("Discovered %d team model module(s): %s", len(module_paths), module_paths)

    summary = {
        "batch_tag": batch_tag,
        "total_rows": len(combined_table),
        "succeeded": [],
        "failed": [],
    }

    for mod_path in module_paths:
        mod_start = time.time()
        logger.info(">>> Invoking %s (batch_tag='%s')", mod_path, batch_tag)
        try:
            mod = importlib.import_module(mod_path)
            if not hasattr(mod, "train_and_log"):
                raise AttributeError(f"Module '{mod_path}' does not expose train_and_log().")

            sig = inspect.signature(mod.train_and_log)
            best_version = getattr(mod, "BEST_VERSION", None)

            if use_best_version_only and "versions" in sig.parameters and best_version is not None:
                logger.info("    Training BEST_VERSION=['%s'] for %s", best_version, mod_path)
                metrics_by_ver = mod.train_and_log(
                    combined_table,
                    batch_tag=batch_tag,
                    versions=[best_version],
                )
            else:
                metrics_by_ver = mod.train_and_log(
                    combined_table,
                    batch_tag=batch_tag,
                )

            # Handle modules if return_models=True was ever defaulted
            if isinstance(metrics_by_ver, tuple):
                metrics_by_ver = metrics_by_ver[0]

            elapsed = time.time() - mod_start
            logger.info(
                "<<< Completed %s in %.2fs | versions=%s",
                mod_path,
                elapsed,
                list(metrics_by_ver.keys()),
            )
            summary["succeeded"].append({
                "module": mod_path,
                "versions": list(metrics_by_ver.keys()),
                "metrics": metrics_by_ver,
                "seconds": round(elapsed, 2),
            })

        except Exception as exc:
            elapsed = time.time() - mod_start
            tb_str = traceback.format_exc()
            logger.error(
                "!!! TRAINING FAILURE in %s after %.2fs (%s: %s)\n%s",
                mod_path,
                elapsed,
                type(exc).__name__,
                exc,
                tb_str,
            )
            summary["failed"].append({
                "module": mod_path,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": tb_str,
                "seconds": round(elapsed, 2),
            })

    if summary["succeeded"]:
        verified_runs = verify_mlflow_logging(batch_tag=batch_tag)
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


def verify_mlflow_logging(batch_tag: str) -> pd.DataFrame:
    """Verify runs for `batch_tag` exist in MLflow with metrics and model artifacts."""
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
        required=True,
        help="ETL batch identifier (e.g., etl_01) for MLflow run names and tags.",
    )
    parser.add_argument(
        "--all-versions",
        action="store_true",
        help="Train all versions across every module instead of restricting to BEST_VERSION.",
    )
    args = parser.parse_args()

    retrain_all_models(
        batch_tag=args.batch_tag,
        use_best_version_only=not args.all_versions,
    )


if __name__ == "__main__":
    main()