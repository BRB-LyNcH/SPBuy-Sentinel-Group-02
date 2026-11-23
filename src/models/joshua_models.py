# """
# Joshua's models (PBI-07 / PBI-08 / PBI-09): the team baseline + gradient-boosting iterations.

#     v1_logreg     Logistic Regression, class_weight="balanced"  - simple, interpretable baseline
#     v2_hgb        HistGradientBoosting, class-weighted           - non-linear, captures interactions
#     v3_hgb_tuned  v2 with more capacity + 3 derived "unusual for this customer" features
#                   (chosen from the error diagnosis in notebooks/03_models_joshua.ipynb)

# Interface shared by the whole team (so PBI-20 can retrain everyone's models):

#     from src.models.joshua_models import train_and_log
#     results = train_and_log(table, batch_tag="base")     # table = build_model_table(...)
#     # ETL time budget: retrain only the best version
#     results = train_and_log(table, batch_tag="XXX", versions=[BEST_VERSION])

# Config comes from environment variables, never hard-coded:
#     MLFLOW_TRACKING_URI   MLflow server URL. If unset, models are trained but not logged.

# Run standalone from the repo root:
#     python -m src.models.joshua_models
# """
# from __future__ import annotations

# import logging
# import os
# import time

# import numpy as np
# import pandas as pd
# from sklearn.compose import ColumnTransformer
# from sklearn.ensemble import HistGradientBoostingClassifier
# from sklearn.impute import SimpleImputer
# from sklearn.linear_model import LogisticRegression
# from sklearn.pipeline import Pipeline
# from sklearn.preprocessing import FunctionTransformer

# from src.evaluation import RANDOM_STATE, best_f1_threshold, evaluate, split_table
# from src.features import FEATURES, make_preprocessor

# log = logging.getLogger(__name__)

# OWNER = "joshua"
# EXPERIMENT = "spbuy-fraud-detection"

# # Derived columns used only by v3. They are computed from shared FEATURES columns, so
# # this file does not change src/features.py (shared by the whole team).
# DERIVED = ["value_vs_customer_avg", "bad_order_rate", "assoc_per_order"]


# def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
#     return (a / b.where(b > 0)).fillna(0.0)


# def add_derived_features(X: pd.DataFrame) -> pd.DataFrame:
#     """Add v3's derived columns to a FEATURES DataFrame (returns a copy)."""
#     X = X.copy()
#     # order size vs what this customer normally pays per order
#     X["value_vs_customer_avg"] = _safe_div(X["order_value"], X["payment_per_order"])
#     # share of recent orders that were cancelled or refunded
#     X["bad_order_rate"] = _safe_div(
#         X["num_cancelled_orders_last_50days"] + X["num_refund_orders_last_50days"],
#         X["num_orders_last_50days"])
#     # linked accounts relative to activity
#     X["assoc_per_order"] = _safe_div(X["num_associated_customers"], X["num_orders_last_50days"])
#     return X

# # name -> (builder, why this version exists). The diagnosis is logged as an MLflow tag.
# VERSIONS = {
#     "v1_logreg": (
#         lambda: Pipeline([
#             ("prep", make_preprocessor(scale=True)),
#             ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)),
#         ]),
#         "Team baseline: linear model on log-scaled features, class-weighted for 11% fraud.",
#     ),
#     "v2_hgb": (
#         lambda: Pipeline([
#             ("prep", make_preprocessor(scale=False)),
#             ("clf", HistGradientBoostingClassifier(
#                 learning_rate=0.1, max_iter=300, max_leaf_nodes=31, class_weight="balanced",
#                 early_stopping=True, random_state=RANDOM_STATE)),
#         ]),
#         "Diagnosis: v1 is limited by linear boundaries (fraud driven by feature interactions). "
#         "v2 uses boosted trees to model them without scaling.",
#     ),
#     "v3_hgb_tuned": (
#         lambda: Pipeline([
#             ("derive", FunctionTransformer(add_derived_features)),
#             ("prep", ColumnTransformer([
#                 ("shared", make_preprocessor(scale=False), FEATURES),
#                 ("derived", SimpleImputer(strategy="median"), DERIVED),
#             ])),
#             ("clf", HistGradientBoostingClassifier(
#                 learning_rate=0.1, max_iter=600, max_leaf_nodes=63, min_samples_leaf=50,
#                 class_weight="balanced", early_stopping=True, random_state=RANDOM_STATE)),
#         ]),
#         "Diagnosis of v2 on validation: train/val PR-AUC gap is small (0.635 vs 0.603) so it is "
#         "not overfitting; weakest in low-fraud countries (MY, TH) and old accounts; feature "
#         "importance led by country, num_associated_customers and account age. v3 adds capacity "
#         "(63 leaves) and 3 derived customer-behaviour features. Gain is small: the shared "
#         "features, not model size, are the bottleneck.",
#     ),
# }

# # Version the ETL retrains when the 3-minute budget is tight (set after comparing test PR-AUC).
# BEST_VERSION = "v3_hgb_tuned"


# def _setup_mlflow() -> bool:
#     uri = os.getenv("MLFLOW_TRACKING_URI")
#     if not uri:
#         log.warning("MLFLOW_TRACKING_URI not set - training without logging to MLflow")
#         return False
#     import mlflow
#     mlflow.set_tracking_uri(uri)
#     mlflow.set_experiment(EXPERIMENT)
#     return True


# def train_and_log(table, batch_tag: str = "base", versions: list[str] | None = None) -> dict:
#     """Train this person's versions on `table`, log them to MLflow, return {version: metrics}.

#     `table` is the output of src.features.build_model_table(). Run names include
#     `batch_tag` (e.g. "joshua_v2_hgb_base") so each ETL run is easy to filter in MLflow.
#     `versions` optionally limits which versions to train (default: all), e.g. [BEST_VERSION].
#     """
#     X_tr, X_va, X_te, y_tr, y_va, y_te = split_table(table)
#     logging_on = _setup_mlflow()
#     if logging_on:
#         import mlflow
#         import mlflow.sklearn  # noqa: F401  (explicit import; mlflow.sklearn is not always auto-loaded)

#     results = {}
#     for name, (build, diagnosis) in VERSIONS.items():
#         if versions is not None and name not in versions:
#             continue
#         t0 = time.time()
#         model = build().fit(X_tr, y_tr)
#         threshold = best_f1_threshold(y_va, model.predict_proba(X_va)[:, 1])
#         metrics = evaluate(y_te, model.predict_proba(X_te)[:, 1], threshold)
#         metrics["train_seconds"] = time.time() - t0
#         results[name] = metrics
#         log.info("%s_%s %s", OWNER, name, {k: round(v, 4) for k, v in metrics.items()})

#         if logging_on:
#             with mlflow.start_run(run_name=f"{OWNER}_{name}_{batch_tag}"):
#                 mlflow.set_tags({"owner": OWNER, "version": name, "batch_tag": batch_tag,
#                                  "diagnosis": diagnosis})
#                 mlflow.log_params({
#                     "n_features": len(FEATURES),
#                     "n_train_rows": len(X_tr),
#                     "split": "GroupShuffleSplit by customer_id 64/16/20",
#                     **{f"clf__{k}": v for k, v in model.named_steps["clf"].get_params().items()
#                        if isinstance(v, (int, float, str, bool, type(None)))},
#                 })
#                 mlflow.log_metrics(metrics)
#                 # artifact_path works on MLflow 2.x and 3.x (name= is MLflow 3 only);
#                 # cloudpickle avoids the skops "untrusted types" error on newer clients.
#                 mlflow.sklearn.log_model(model, artifact_path="model",
#                                          serialization_format="cloudpickle")
#     return results


# if __name__ == "__main__":
#     from src.cleaning import clean_all, load_raw
#     from src.features import build_model_table

#     logging.basicConfig(level=logging.INFO, format="%(message)s")
#     data_dir = os.getenv("DATA_DIR", "data/raw")
#     tbl = build_model_table(*clean_all(*load_raw(data_dir, suffix="base")))
#     train_and_log(tbl, batch_tag="base")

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

Config comes from environment variables (loaded from .env via python-dotenv), never hard-coded:
    MLFLOW_TRACKING_URI   MLflow server URL (falls back to MFLOW if set; UI '/#/' suffix is stripped).
                          If unset, models are trained but not logged.

Run standalone from the repo root:
    python -m src.models.joshua_models
    python -m src.models.joshua_models --infer --run-id <RUN_ID>
    python -m src.models.joshua_models --infer --champion
"""

from __future__ import annotations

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

from src.evaluation import RANDOM_STATE, best_f1_threshold, evaluate, split_table
from src.features import FEATURES, make_preprocessor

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
    # Current order value relative to this customer's historical average per order
    X["value_vs_customer_avg"] = _safe_div(X["order_value"], X["payment_per_order"])
    # Proportion of recent orders (last 50 days) that were cancelled or refunded
    X["bad_order_rate"] = _safe_div(
        X["num_cancelled_orders_last_50days"] + X["num_refund_orders_last_50days"],
        X["num_orders_last_50days"],
    )
    # Linked customer accounts normalized by recent order volume
    X["assoc_per_order"] = _safe_div(X["num_associated_customers"], X["num_orders_last_50days"])
    return X


# Model registry: version_name -> (pipeline_builder, validation_diagnosis_note).
# The diagnosis note is logged as an MLflow tag for experiment traceability (PBI-09).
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
                learning_rate=0.05, max_iter=800, max_leaf_nodes=63, min_samples_leaf=50,
                class_weight="balanced", early_stopping=True, random_state=RANDOM_STATE)),
        ]),
        "Diagnosis of v2 on validation: train/val PR-AUC gap is small (0.635 vs 0.603) so it is "
        "not overfitting; weakest in low-fraud countries (MY, TH) and old accounts; feature "
        "importance led by country, num_associated_customers and account age. v3 adds capacity "
        "(lr=0.05, 63 leaves, 800 iters) and 3 derived customer-behaviour features. Gain is small "
        "(+0.003 test PR-AUC over v2): the shared features, not model size, are the bottleneck.",
    ),
}

# Version selected by PBI-20 ETL when the 3-minute budget is tight (chosen by test PR-AUC).
BEST_VERSION = "v3_hgb_tuned"


def _setup_mlflow() -> bool:
    """Load .env and configure the MLflow tracking URI and shared experiment.

    Returns True if a tracking URI is configured and logging is enabled; False otherwise.
    """
    load_dotenv()
    raw_uri = os.getenv("MLFLOW_TRACKING_URI") or os.getenv("MFLOW")
    if not raw_uri:
        log.warning("MLFLOW_TRACKING_URI / MFLOW not set - training without logging to MLflow")
        return False

    # Strip any browser UI hash fragment (e.g. '/#/') so REST API calls resolve cleanly
    uri = raw_uri.split("#")[0].rstrip("/")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT)
    log.info("Connected to MLflow tracking server: %s (experiment: %s)", uri, EXPERIMENT)
    return True


def train_and_log(table: pd.DataFrame, batch_tag: str = "base", versions: list[str] | None = None) -> dict:
    """Train Joshua's model versions on `table`, log runs to MLflow, and return {version: metrics}.

    Args:
        table: Output DataFrame from `src.features.build_model_table()`.
        batch_tag: Suffix appended to MLflow run names (e.g. "joshua_v2_hgb_base") for ETL filtering.
        versions: Optional list of version names to train (defaults to all; e.g. [BEST_VERSION]).
    """
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_table(table)
    logging_on = _setup_mlflow()

    results = {}
    for name, (build, diagnosis) in VERSIONS.items():
        if versions is not None and name not in versions:
            continue

        t0 = time.time()
        model = build().fit(X_tr, y_tr)
        # Tune classification threshold on validation set to maximize F1, then evaluate on test set
        threshold = best_f1_threshold(y_va, model.predict_proba(X_va)[:, 1])
        test_probs = model.predict_proba(X_te)[:, 1]
        metrics = evaluate(y_te, test_probs, threshold)

        tn, fp, fn, tp = confusion_matrix(y_te, (test_probs >= threshold).astype(int)).ravel()
        metrics.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
        metrics["train_seconds"] = time.time() - t0

        results[name] = metrics
        log.info("%s_%s %s", OWNER, name, {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()})

        if logging_on:
            with mlflow.start_run(run_name=f"{OWNER}_{name}_{batch_tag}"):
                mlflow.set_tags({
                    "owner": OWNER,
                    "version": name,
                    "batch_tag": batch_tag,
                    "diagnosis": diagnosis,
                })
                mlflow.log_params({
                    "model_type": type(model.named_steps["clf"]).__name__,
                    "n_features": len(FEATURES) + (len(DERIVED) if name == "v3_hgb_tuned" else 0),
                    "n_train_rows": len(X_tr),
                    "split": "GroupShuffleSplit by customer_id 64/16/20",
                    **{f"clf__{k}": v for k, v in model.named_steps["clf"].get_params().items()
                       if isinstance(v, (int, float, str, bool, type(None)))},
                })
                mlflow.log_metrics(metrics)

                # Log as an MLflow sklearn model (creates MLmodel metadata required for Model Registry)
                mlflow.sklearn.log_model(
                    model,
                    artifact_path="model",
                    serialization_format="cloudpickle",
                )
    return results


def load_logged_model(run_id: str, tracking_uri: str | None = None):
    """Load an MLflow-logged sklearn pipeline from a specific run_id."""
    if not run_id:
        raise ValueError("`run_id` is required (do not hard-code run IDs).")

    if tracking_uri:
        uri = tracking_uri.split("#")[0].rstrip("/")
        mlflow.set_tracking_uri(uri)
    elif not _setup_mlflow():
        raise RuntimeError("MLFLOW_TRACKING_URI / MFLOW is not configured.")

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
        raise RuntimeError("MLFLOW_TRACKING_URI / MFLOW is not configured.")

    model_uri = f"models:/{model_name}@{alias}"
    model = mlflow.sklearn.load_model(model_uri)

    if threshold is None:
        client = MlflowClient()
        mv = client.get_model_version_by_alias(model_name, alias)
        run = mlflow.get_run(mv.run_id)
        threshold = run.data.metrics.get("threshold", 0.5)

    X = table_or_features[FEATURES] if set(FEATURES).issubset(table_or_features.columns) else table_or_features
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)
    return probs, preds


if __name__ == "__main__":
    import argparse
    from src.cleaning import clean_all, load_raw
    from src.features import build_model_table

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser(description="Train or run inference with Joshua's fraud models.")
    parser.add_argument("--infer", action="store_true", help="Run inference instead of training.")
    parser.add_argument("--run-id", type=str, default=None, help="MLflow run_id for --infer.")
    parser.add_argument("--champion", action="store_true", help="Use registered @champion model for --infer.")
    args = parser.parse_args()

    data_dir = os.getenv("DATA_DIR", "data/raw")
    tbl = build_model_table(*clean_all(*load_raw(data_dir, suffix="base")))

    if args.infer:
        if args.run_id:
            probs, preds = predict_with_run(tbl, run_id=args.run_id)
        elif args.champion:
            probs, preds = predict_with_champion(tbl)
        else:
            parser.error("--infer requires either --run-id <RUN_ID> or --champion.")
        log.info("Inference complete on %d rows — flagged %d orders (%.2f%%)",
                 len(preds), int(preds.sum()), 100 * preds.mean())
    else:
        train_and_log(tbl, batch_tag="base")