"""
Joshua's models (PBI-07 / PBI-08 / PBI-09): the team baseline + gradient-boosting iterations.

    v1_logreg     Logistic Regression, class_weight="balanced"  - simple, interpretable baseline
    v2_hgb        HistGradientBoosting, class-weighted           - non-linear, captures interactions
    v3_hgb_tuned  v2 with more capacity + 3 derived "unusual for this customer" features
                  (chosen from the error diagnosis in notebooks/03_models_joshua.ipynb)

Interface shared by the whole team (so PBI-20 can retrain everyone's models):

    from src.models.joshua_models import train_and_log
    results = train_and_log(table, batch_tag="base")     # table = build_model_table(...)
    # ETL time budget: retrain only the best version
    results = train_and_log(table, batch_tag="XXX", versions=[BEST_VERSION])

Config comes from environment variables, never hard-coded:
    MLFLOW_TRACKING_URI   MLflow server URL. If unset, models are trained but not logged.

Run standalone from the repo root:
    python -m src.models.joshua_models
"""
from __future__ import annotations

import logging
import os
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.evaluation import RANDOM_STATE, best_f1_threshold, evaluate, split_table
from src.features import FEATURES, make_preprocessor

log = logging.getLogger(__name__)

OWNER = "joshua"
EXPERIMENT = "spbuy-fraud-detection"

# Derived columns used only by v3. They are computed from shared FEATURES columns, so
# this file does not change src/features.py (shared by the whole team).
DERIVED = ["value_vs_customer_avg", "bad_order_rate", "assoc_per_order"]


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a / b.where(b > 0)).fillna(0.0)


def add_derived_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add v3's derived columns to a FEATURES DataFrame (returns a copy)."""
    X = X.copy()
    # order size vs what this customer normally pays per order
    X["value_vs_customer_avg"] = _safe_div(X["order_value"], X["payment_per_order"])
    # share of recent orders that were cancelled or refunded
    X["bad_order_rate"] = _safe_div(
        X["num_cancelled_orders_last_50days"] + X["num_refund_orders_last_50days"],
        X["num_orders_last_50days"])
    # linked accounts relative to activity
    X["assoc_per_order"] = _safe_div(X["num_associated_customers"], X["num_orders_last_50days"])
    return X

# name -> (builder, why this version exists). The diagnosis is logged as an MLflow tag.
VERSIONS = {
    "v1_logreg": (
        lambda: Pipeline([
            ("prep", make_preprocessor(scale=True)),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)),
        ]),
        "Team baseline: linear model on log-scaled features, class-weighted for 11% fraud.",
    ),
    "v2_hgb": (
        lambda: Pipeline([
            ("prep", make_preprocessor(scale=False)),
            ("clf", HistGradientBoostingClassifier(
                learning_rate=0.1, max_iter=300, max_leaf_nodes=31, class_weight="balanced",
                early_stopping=True, random_state=RANDOM_STATE)),
        ]),
        "Diagnosis: v1 is limited by linear boundaries (fraud driven by feature interactions). "
        "v2 uses boosted trees to model them without scaling.",
    ),
    "v3_hgb_tuned": (
        lambda: Pipeline([
            ("derive", FunctionTransformer(add_derived_features)),
            ("prep", ColumnTransformer([
                ("shared", make_preprocessor(scale=False), FEATURES),
                ("derived", SimpleImputer(strategy="median"), DERIVED),
            ])),
            ("clf", HistGradientBoostingClassifier(
                learning_rate=0.1, max_iter=600, max_leaf_nodes=63, min_samples_leaf=50,
                class_weight="balanced", early_stopping=True, random_state=RANDOM_STATE)),
        ]),
        "Diagnosis of v2 on validation: train/val PR-AUC gap is small (0.635 vs 0.603) so it is "
        "not overfitting; weakest in low-fraud countries (MY, TH) and old accounts; feature "
        "importance led by country, num_associated_customers and account age. v3 adds capacity "
        "(63 leaves) and 3 derived customer-behaviour features. Gain is small: the shared "
        "features, not model size, are the bottleneck.",
    ),
}

# Version the ETL retrains when the 3-minute budget is tight (set after comparing test PR-AUC).
BEST_VERSION = "v3_hgb_tuned"


def _setup_mlflow() -> bool:
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if not uri:
        log.warning("MLFLOW_TRACKING_URI not set - training without logging to MLflow")
        return False
    import mlflow
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT)
    return True


def train_and_log(table, batch_tag: str = "base", versions: list[str] | None = None) -> dict:
    """Train this person's versions on `table`, log them to MLflow, return {version: metrics}.

    `table` is the output of src.features.build_model_table(). Run names include
    `batch_tag` (e.g. "joshua_v2_hgb_base") so each ETL run is easy to filter in MLflow.
    `versions` optionally limits which versions to train (default: all), e.g. [BEST_VERSION].
    """
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_table(table)
    logging_on = _setup_mlflow()
    if logging_on:
        import mlflow
        import mlflow.sklearn  # noqa: F401  (explicit import; mlflow.sklearn is not always auto-loaded)

    results = {}
    for name, (build, diagnosis) in VERSIONS.items():
        if versions is not None and name not in versions:
            continue
        t0 = time.time()
        model = build().fit(X_tr, y_tr)
        threshold = best_f1_threshold(y_va, model.predict_proba(X_va)[:, 1])
        metrics = evaluate(y_te, model.predict_proba(X_te)[:, 1], threshold)
        metrics["train_seconds"] = time.time() - t0
        results[name] = metrics
        log.info("%s_%s %s", OWNER, name, {k: round(v, 4) for k, v in metrics.items()})

        if logging_on:
            with mlflow.start_run(run_name=f"{OWNER}_{name}_{batch_tag}"):
                mlflow.set_tags({"owner": OWNER, "version": name, "batch_tag": batch_tag,
                                 "diagnosis": diagnosis})
                mlflow.log_params({
                    "n_features": len(FEATURES),
                    "n_train_rows": len(X_tr),
                    "split": "GroupShuffleSplit by customer_id 64/16/20",
                    **{f"clf__{k}": v for k, v in model.named_steps["clf"].get_params().items()
                       if isinstance(v, (int, float, str, bool, type(None)))},
                })
                mlflow.log_metrics(metrics)
                # artifact_path works on MLflow 2.x and 3.x (name= is MLflow 3 only);
                # cloudpickle avoids the skops "untrusted types" error on newer clients.
                mlflow.sklearn.log_model(model, artifact_path="model",
                                         serialization_format="cloudpickle")
    return results


if __name__ == "__main__":
    from src.cleaning import clean_all, load_raw
    from src.features import build_model_table

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    data_dir = os.getenv("DATA_DIR", "data/raw")
    tbl = build_model_table(*clean_all(*load_raw(data_dir, suffix="base")))
    train_and_log(tbl, batch_tag="base")