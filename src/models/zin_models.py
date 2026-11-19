"""
PBI-08 - Zin's fraud models (2 versions), logged to MLflow.

Uses the team's shared split and metrics from src/evaluation.py (PBI-06):
customer-grouped 64/16/20 train/validation/test, decision threshold chosen on
validation (best F1), final numbers on test only.

Version 1  "v1_random_forest"
    Random Forest, depth-limited (max_depth=12), class_weight="balanced".
    Why: a different model family from the team baseline (logistic regression).
    Trees capture the non-linear, threshold-like fraud signals found in the EDA
    (e.g. >10 linked accounts -> ~58% fraud; accounts <30 days old -> ~41% fraud).

Version 2  "v2_extra_trees"
    Extra Trees, unlimited depth with min_samples_leaf=20, max_features=0.7,
    bootstrap subsample of 30% per tree.
    Diagnosis of v1: the depth cap (12) limits how finely v1 can split the
    strongest signals, but simply growing deeper Random Forest trees was too slow
    for the 3-minute ETL (~96 s on a 2-core laptop). Extra Trees uses random split
    points, so trees can grow deeper while staying fast, and the extra randomness
    acts as regularisation against overfitting deep trees.
    Result on base data: PR-AUC 0.570 -> 0.587, F1 0.584 -> 0.590, ~25% faster.

Run from the repo root:
    python -m src.models.zin_models                    # base data in data/raw
    python -m src.models.zin_models --batch-tag etl_01  # label runs after an ETL batch
    python -m src.models.zin_models --best-only         # only BEST_VERSION (ETL time budget)

Configuration (never hard-coded):
    MLFLOW_TRACKING_URI   team MLflow server; if unset, metrics are printed but not logged
    DATA_DIR              folder with the CSVs (default: data/raw)
"""

from __future__ import annotations

import argparse
import os
import time

import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.cleaning import clean_all, load_raw
from src.evaluation import best_f1_threshold, evaluate, split_table
from src.features import FEATURES, build_model_table, make_preprocessor

OWNER = "zin"
RANDOM_STATE = 42
EXPERIMENT = "spbuy-fraud-detection"

# Why each version exists (logged as an MLflow tag for the "diagnose & optimise" marks)
DIAGNOSIS = {
    "v1_random_forest": "Baseline tree ensemble: different family from team LogReg baseline; "
                        "captures non-linear threshold effects (linked accounts, account age).",
    "v2_extra_trees": "v1 depth cap (12) limits splits on strongest signals; deeper RF too slow for "
                      "3-min ETL. Extra Trees grows deeper trees faster, randomness regularises.",
}


# Version the ETL retrains when the 3-minute budget is tight (best test PR-AUC / F1, and faster).
BEST_VERSION = "v2_extra_trees"


def _load_env() -> None:
    """Read MLFLOW_TRACKING_URI etc. from the repo's .env file (if python-dotenv is installed).

    Called inside train_and_log so the script, the notebook and the ETL all pick up .env.
    load_dotenv() never overwrites variables that are already set in the environment.
    """
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass


def build_models() -> dict[str, Pipeline]:
    """Zin's two model versions (tree models -> no scaling needed)."""
    return {
        "v1_random_forest": Pipeline([
            ("prep", make_preprocessor(scale=False)),
            ("clf", RandomForestClassifier(
                n_estimators=100, max_depth=12, min_samples_leaf=50,
                class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE)),
        ]),
        "v2_extra_trees": Pipeline([
            ("prep", make_preprocessor(scale=False)),
            ("clf", ExtraTreesClassifier(
                n_estimators=150, max_depth=None, min_samples_leaf=20, max_features=0.7,
                bootstrap=True, max_samples=0.3, class_weight="balanced",
                n_jobs=-1, random_state=RANDOM_STATE)),
        ]),
    }


def _clf_params(model: Pipeline) -> dict:
    """Simple (loggable) hyper-parameters of the classifier step."""
    params = {f"clf__{k}": v for k, v in model.named_steps["clf"].get_params().items()
              if isinstance(v, (int, float, str, bool, type(None)))}
    params["algorithm"] = type(model.named_steps["clf"]).__name__
    return params


def train_and_log(table: pd.DataFrame, batch_tag: str = "base", return_models: bool = False,
                  versions: list[str] | None = None):
    """Train Zin's versions on one modelling table; log to MLflow if MLFLOW_TRACKING_URI is set.

    Returns {version: metrics}. The ETL pipeline (PBI-20) calls this to retrain on old + new data.
    versions limits which versions to train (default: all), e.g. versions=[BEST_VERSION] in the
    ETL to stay inside the 3-minute demo limit.
    With return_models=True it returns ({version: metrics}, {version: fitted pipeline}) so a
    notebook can draw charts from the same models without training them twice.
    """
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_table(table)

    _load_env()
    use_mlflow = bool(os.getenv("MLFLOW_TRACKING_URI"))
    if use_mlflow:
        import mlflow
        import mlflow.sklearn
        mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
        mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT", EXPERIMENT))

    results: dict[str, dict] = {}
    models = {name: model for name, model in build_models().items()
              if versions is None or name in versions}
    for version, model in models.items():
        start = time.time()
        model.fit(X_tr, y_tr)
        threshold = best_f1_threshold(y_va, model.predict_proba(X_va)[:, 1])
        metrics = evaluate(y_te, model.predict_proba(X_te)[:, 1], threshold)
        metrics["train_seconds"] = time.time() - start
        results[version] = metrics
        print(f"{OWNER}_{version}_{batch_tag}: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

        if use_mlflow:
            with mlflow.start_run(run_name=f"{OWNER}_{version}_{batch_tag}"):
                mlflow.set_tags({"owner": OWNER, "version": version, "batch_tag": batch_tag,
                                 "pbi": "PBI-08", "diagnosis": DIAGNOSIS[version]})
                mlflow.log_params({**_clf_params(model), "features": len(FEATURES),
                                   "split": "GroupShuffleSplit by customer_id, 64/16/20 train/val/test",
                                   "n_train": len(X_tr), "n_val": len(X_va), "n_test": len(X_te)})
                mlflow.log_metrics(metrics)
                # artifact_path works in MLflow 2 and 3; cloudpickle because newer clients
                # reject this pipeline with the default "skops" format
                mlflow.sklearn.log_model(model, artifact_path="model", serialization_format="cloudpickle",
                                         input_example=X_te.head(5))
    if return_models:
        return results, models
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Zin's fraud models (PBI-08).")
    parser.add_argument("--data-dir", default=os.getenv("DATA_DIR", "data/raw"))
    parser.add_argument("--suffix", default="base", help="e.g. base -> customers_base.csv")
    parser.add_argument("--batch-tag", default="base", help="label for MLflow run names")
    parser.add_argument("--best-only", action="store_true", help=f"train only {BEST_VERSION}")
    args = parser.parse_args()

    _load_env()
    table = build_model_table(*clean_all(*load_raw(args.data_dir, suffix=args.suffix)))
    print(f"Modelling table: {len(table):,} rows")
    results = train_and_log(table, batch_tag=args.batch_tag,
                            versions=[BEST_VERSION] if args.best_only else None)
    print(pd.DataFrame(results).T.round(4).to_string())


if __name__ == "__main__":
    main()
