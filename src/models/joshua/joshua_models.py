"""
Joshua's models (PBI-07 / PBI-08): the team baseline + a gradient-boosting model.

    v1_logreg  Logistic Regression, class_weight="balanced"  - simple, interpretable baseline
    v2_hgb     HistGradientBoosting, class-weighted           - non-linear, captures interactions

Interface shared by the whole team (so PBI-20 can retrain everyone's models):

    from src.models.joshua_models import train_and_log
    results = train_and_log(table, batch_tag="base")     # table = build_model_table(...)

Config comes from environment variables, never hard-coded:
    MLFLOW_TRACKING_URI   MLflow server URL. If unset, models are trained but not logged.

Run standalone from the repo root:
    python -m src.models.joshua_models
"""
from __future__ import annotations

import logging
import os
import time

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.evaluation import RANDOM_STATE, best_f1_threshold, evaluate, split_table
from src.features import FEATURES, make_preprocessor

log = logging.getLogger(__name__)

OWNER = "joshua"
EXPERIMENT = "spbuy-fraud-detection"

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
}


def _setup_mlflow() -> bool:
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if not uri:
        log.warning("MLFLOW_TRACKING_URI not set - training without logging to MLflow")
        return False
    import mlflow
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT)
    return True


def train_and_log(table, batch_tag: str = "base") -> dict:
    """Train this person's versions on `table`, log them to MLflow, return {version: metrics}.

    `table` is the output of src.features.build_model_table(). Run names include
    `batch_tag` (e.g. "joshua_v2_hgb_base") so each ETL run is easy to filter in MLflow.
    """
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_table(table)
    logging_on = _setup_mlflow()
    if logging_on:
        import mlflow
        import mlflow.sklearn  # noqa: F401  (explicit import; mlflow.sklearn is not always auto-loaded)

    results = {}
    for name, (build, diagnosis) in VERSIONS.items():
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