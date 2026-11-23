"""
Joshua's models (PBI-07 / PBI-08 / PBI-09): the team baseline + gradient-boosting iterations.

Uses the team's shared split and metrics from src/evaluation.py (PBI-06):
customer-grouped 64/16/20 train/validation/test, decision threshold chosen on
validation (best F1), final numbers on test only.

Version 1  "v1_logreg"
    Logistic Regression, class_weight="balanced" - simple, interpretable linear baseline.

Version 2  "v2_hgb"
    HistGradientBoosting, class_weight="balanced" - non-linear, captures feature interactions
    without scaling. Selected as Top 1 Champion model in team Scrum comparison.

Version 3  "v3_hgb_tuned"
    v2 with higher capacity (lr=0.05, max_iter=800, max_leaf_nodes=63, min_samples_leaf=50)
    + 3 derived customer-behaviour ratio features (chosen from error diagnosis in
    notebooks/03_models_joshua.ipynb).

Interface shared by the whole team (so PBI-20 can retrain everyone's models):

    from src.models.joshua_models import train_and_log, BEST_VERSION
    results = train_and_log(table, batch_tag="base")
    results = train_and_log(table, batch_tag="etl_01", versions=[BEST_VERSION])

Run from the repo root:
    python -m src.models.joshua_models
    python -m src.models.joshua_models --batch-tag etl_01
    python -m src.models.joshua_models --infer --champion
    python -m src.models.joshua_models --infer --run-id <RUN_ID>

Configuration (never hard-coded; loaded from .env via python-dotenv):
    MLFLOW_TRACKING_URI   team MLflow server (falls back to MFLOW; strips UI '/#/' suffix)
    MLFLOW_EXPERIMENT     experiment name (default: spbuy-fraud-detection)
    DATA_DIR              folder with the CSVs (default: data/raw)
"""

from __future__ import annotations

import argparse
import logging
import os
import time

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.cleaning import clean_all, load_raw
from src.evaluation import RANDOM_STATE, best_f1_threshold, evaluate, split_table
from src.features import FEATURES, build_model_table, make_preprocessor

log = logging.getLogger(__name__)

OWNER = "joshua"
EXPERIMENT = "spbuy-fraud-detection"
REGISTERED_MODEL_NAME = "spbuy-fraud-detector"

# Derived columns used only by v3. Computed from shared FEATURES columns so this module
# does not alter src/features.py (which is shared across the team).
DERIVED = ["value_vs_customer_avg", "bad_order_rate", "assoc_per_order"]


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    """Divide `a` by `b`, safely returning 0.0 where `b <= 0` or missing."""
    return (a / b.where(b > 0)).fillna(0.0)


def add_derived_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add v3's derived behavioural ratio features to a FEATURES DataFrame (returns a copy)."""
    X = X.copy()
    X["value_vs_customer_avg"] = _safe_div(X["order_value"], X["payment_per_order"])
    X["bad_order_rate"] = _safe_div(
        X["num_cancelled_orders_last_50days"] + X["num_refund_orders_last_50days"],
        X["num_orders_last_50days"],
    )
    X["assoc_per_order"] = _safe_div(X["num_associated_customers"], X["num_orders_last_50days"])
    return X


DIAGNOSIS = {
    "v1_logreg": (
        "Team baseline: linear model on log-scaled features, class-weighted for 11% fraud."
    ),
    "v2_hgb": (
        "Diagnosis: v1 is limited by linear boundaries (fraud driven by feature interactions). "
        "v2 uses boosted trees to model them without scaling."
    ),
    "v3_hgb_tuned": (
        "Diagnosis of v2 on validation: train/val PR-AUC gap is small (0.635 vs 0.603) so it is "
        "not overfitting; weakest in low-fraud countries (MY, TH) and old accounts; feature "
        "importance led by country, num_associated_customers and account age. v3 adds capacity "
        "(lr=0.05, 63 leaves, 800 iters) and 3 derived customer-behaviour features. Gain is small "
        "(+0.003 test PR-AUC over v2): the shared features, not model size, are the bottleneck."
    ),
}

# Version selected by PBI-20 ETL when the 3-minute budget is tight (aligned with team's Top 1 choice).
BEST_VERSION = "v2_hgb"


def build_models() -> dict[str, Pipeline]:
    """Build Joshua's three model versions."""
    return {
        "v1_logreg": Pipeline([
            ("prep", make_preprocessor(scale=True)),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)),
        ]),
        "v2_hgb": Pipeline([
            ("prep", make_preprocessor(scale=False)),
            ("clf", HistGradientBoostingClassifier(
                learning_rate=0.1, max_iter=300, max_leaf_nodes=31, class_weight="balanced",
                early_stopping=True, random_state=RANDOM_STATE)),
        ]),
        "v3_hgb_tuned": Pipeline([
            ("derive", FunctionTransformer(add_derived_features)),
            ("prep", ColumnTransformer([
                ("shared", make_preprocessor(scale=False), FEATURES),
                ("derived", SimpleImputer(strategy="median"), DERIVED),
            ])),
            ("clf", HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=800, max_leaf_nodes=63, min_samples_leaf=50,
                class_weight="balanced", early_stopping=True, random_state=RANDOM_STATE)),
        ]),
    }


def _clf_params(model: Pipeline, version: str) -> dict:
    """Loggable hyper-parameters matching Zin's and Jayden's MLflow param schema."""
    clf = model.named_steps["clf"]
    params = {
        f"clf__{k}": v for k, v in clf.get_params().items()
        if isinstance(v, (int, float, str, bool, type(None)))
    }
    n_feat = len(FEATURES) + (len(DERIVED) if version == "v3_hgb_tuned" else 0)
    params["algorithm"] = type(clf).__name__
    params["features"] = n_feat
    return params


def _setup_mlflow() -> bool:
    """Load .env and configure the MLflow tracking URI and shared experiment."""
    load_dotenv()
    raw_uri = os.getenv("MLFLOW_TRACKING_URI") or os.getenv("MFLOW")
    if not raw_uri:
        log.warning("MLFLOW_TRACKING_URI not set - training without logging to MLflow")
        return False

    uri = raw_uri.split("#")[0].rstrip("/")
    exp_name = os.getenv("MLFLOW_EXPERIMENT", EXPERIMENT)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(exp_name)
    log.info("Connected to MLflow tracking server: %s (experiment: %s)", uri, exp_name)
    return True


def train_and_log(
    table: pd.DataFrame,
    batch_tag: str = "base",
    versions: list[str] | None = None,
    return_models: bool = False,
) -> dict[str, dict] | tuple[dict[str, dict], dict[str, Pipeline]]:
    """Train Joshua's model versions on `table`, log runs to MLflow, and return {version: metrics}.

    Args:
        table: Output DataFrame from `src.features.build_model_table()`.
        batch_tag: Suffix appended to MLflow run names (e.g. "joshua_v2_hgb_base") for ETL filtering.
        versions: Optional list of version names to train (defaults to all; e.g. [BEST_VERSION]).
        return_models: If True, returns (results, fitted_models) for notebook plotting without retraining.
    """
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_table(table)
    use_mlflow = _setup_mlflow()

    results: dict[str, dict] = {}
    fitted_models: dict[str, Pipeline] = {}

    for version, model in build_models().items():
        if versions is not None and version not in versions:
            continue

        start = time.time()
        model.fit(X_tr, y_tr)
        threshold = best_f1_threshold(y_va, model.predict_proba(X_va)[:, 1])
        test_probs = model.predict_proba(X_te)[:, 1]
        metrics = evaluate(y_te, test_probs, threshold)

        tn, fp, fn, tp = confusion_matrix(y_te, (test_probs >= threshold).astype(int)).ravel()
        metrics.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
        metrics["train_seconds"] = time.time() - start

        results[version] = metrics
        fitted_models[version] = model
        print(
            f"{OWNER}_{version}_{batch_tag}: "
            + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items())
        )

        if use_mlflow:
            with mlflow.start_run(run_name=f"{OWNER}_{version}_{batch_tag}"):
                mlflow.set_tags({
                    "owner": OWNER,
                    "version": version,
                    "batch_tag": batch_tag,
                    "pbi": "PBI-07/PBI-08/PBI-09",
                    "diagnosis": DIAGNOSIS[version],
                })
                mlflow.log_params({
                    **_clf_params(model, version),
                    "split": "GroupShuffleSplit by customer_id, 64/16/20 train/val/test",
                    "n_train": len(X_tr),
                    "n_val": len(X_va),
                    "n_test": len(X_te),
                })
                mlflow.log_metrics(metrics)
                mlflow.sklearn.log_model(
                    model,
                    artifact_path="model",
                    serialization_format="cloudpickle",
                    input_example=X_te.head(5),
                )

    if return_models:
        return results, fitted_models
    return results


def load_logged_model(run_id: str, tracking_uri: str | None = None):
    """Load an MLflow-logged sklearn pipeline from a specific run_id."""
    if not run_id:
        raise ValueError("`run_id` is required (do not hard-code run IDs).")

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri.split("#")[0].rstrip("/"))
    elif not _setup_mlflow():
        raise RuntimeError("MLFLOW_TRACKING_URI is not configured.")

    return mlflow.sklearn.load_model(f"runs:/{run_id}/model")


def predict_with_run(
    table_or_features: pd.DataFrame,
    run_id: str,
    threshold: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a logged model by run_id and return (fraud_probabilities, binary_predictions)."""
    model = load_logged_model(run_id=run_id)
    if threshold is None:
        run = mlflow.get_run(run_id)
        threshold = run.data.metrics.get("threshold", 0.5)

    X = table_or_features[FEATURES] if set(FEATURES).issubset(table_or_features.columns) else table_or_features
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)
    return probs, preds


def predict_with_champion(
    table_or_features: pd.DataFrame,
    model_name: str = REGISTERED_MODEL_NAME,
    alias: str = "champion",
    threshold: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load the registered champion model (`models:/<model_name>@<alias>`) and return (probs, preds)."""
    if not _setup_mlflow():
        raise RuntimeError("MLFLOW_TRACKING_URI is not configured.")

    model = mlflow.sklearn.load_model(f"models:/{model_name}@{alias}")

    if threshold is None:
        client = MlflowClient()
        mv = client.get_model_version_by_alias(model_name, alias)
        run = mlflow.get_run(mv.run_id)
        threshold = run.data.metrics.get("threshold", 0.5)

    X = table_or_features[FEATURES] if set(FEATURES).issubset(table_or_features.columns) else table_or_features
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)
    return probs, preds


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser(description="Train or run inference with Joshua's fraud models.")
    parser.add_argument("--data-dir", default=os.getenv("DATA_DIR", "data/raw"))
    parser.add_argument("--suffix", default="base", help="e.g. base -> customers_base.csv")
    parser.add_argument("--batch-tag", default="base", help="label for MLflow run names")
    parser.add_argument("--versions", nargs="+", default=None, help="Optional subset of versions (e.g. v2_hgb)")
    parser.add_argument("--infer", action="store_true", help="Run inference instead of training.")
    parser.add_argument("--run-id", type=str, default=None, help="MLflow run_id for --infer.")
    parser.add_argument("--champion", action="store_true", help="Use registered @champion model for --infer.")
    args = parser.parse_args()

    load_dotenv()
    table = build_model_table(*clean_all(*load_raw(args.data_dir, suffix=args.suffix)))

    if args.infer:
        if args.run_id:
            probs, preds = predict_with_run(table, run_id=args.run_id)
        elif args.champion:
            probs, preds = predict_with_champion(table)
        else:
            parser.error("--infer requires either --run-id <RUN_ID> or --champion.")
        print(f"Inference complete on {len(preds):,} rows — flagged {int(preds.sum()):,} orders ({100 * preds.mean():.2f}%)")
    else:
        print(f"Modelling table: {len(table):,} rows")
        results = train_and_log(table, batch_tag=args.batch_tag, versions=args.versions)
        print(pd.DataFrame(results).T.round(4).to_string())


if __name__ == "__main__":
    main()