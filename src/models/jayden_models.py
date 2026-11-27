"""
PBI-07 / PBI-08 - Jayden's fraud models (2 tuned versions), logged to MLflow.

Uses the team's shared split and metrics from src/evaluation.py (PBI-06):
customer-grouped 64/16/20 train/validation/test, decision threshold chosen on
validation (best F1), final numbers on test only.

Version "v2_svc_rbf"   RBF Support Vector Classifier (tuned: C=1, gamma=0.1, no class weighting)
Version "v2_knn"       K-Nearest Neighbours (tuned: k=31, distance-weighted votes, Manhattan distance)

Both are the IMPROVED versions from notebook 02_jayden_svc_knn.ipynb, where the base versions
(SVC C=1/gamma="scale"/balanced; KNN k=5/uniform/Euclidean) were built, diagnosed and tuned with
customer-grouped grid searches. Only the improved versions are logged (the base versions and the
analysis live in the notebook). Both algorithms are distance based, so they use the shared
preprocessor with scale=True.

Interface shared by the whole team (PBI-20 retrains everyone's models with it):

    from src.models.jayden_models import train_and_log, VERSIONS
    results = train_and_log(table, batch_tag="base")                        # both versions
    results = train_and_log(table, batch_tag="etl_01", versions=["v2_knn"])  # ONE version

Run from the repo root:
    python -m src.models.jayden_models                     # base data in data/raw
    python -m src.models.jayden_models --batch-tag etl_01  # label runs after an ETL batch
    python -m src.models.jayden_models --versions v2_knn   # retrain just one version

Configuration (never hard-coded):
    MLFLOW_TRACKING_URI      team MLflow server; if unset, metrics are printed but not logged
    MLFLOW_EXPERIMENT        experiment name (default: spbuy-fraud-detection)
    DATA_DIR                 folder with the CSVs (default: data/raw)
    JAYDEN_SVC_COMPONENTS    Nystroem components for the SVC (default: 150)
    JAYDEN_KNN_COMPONENTS    SVD dimensions for KNN (default: 6; 0 = no reduction, exact KNN)

===============================================================================================
NOTES: WHY THESE ARE NOT EXACTLY THE NOTEBOOK MODELS
===============================================================================================
The notebook models were tuned on training SAMPLES (SVC: 20k rows) with the exact algorithms.
The ETL (PBI-20) retrains every model on the FULL training set (608,580 rows x 38 features on the
base data) inside a 3-minute budget, so the hyper-parameters are carried over but the algorithms
are approximated. Each deviation below was forced by a measured limit, not chosen for accuracy.

1. Preprocessing is shared. The preprocessor is fitted once and train/val/test are transformed
   once for both models (~5 s) instead of once per model.

2. SVC: exact RBF-SVC -> Nystroem(rbf) + linear SVM (SGD, hinge) + Platt calibration.
   - Why: the exact solver is O(n^2) in rows; the notebook's base SVC already needed ~120 s to fit
     on a 20k sample and ~155 s to score validation. It cannot train on 608k rows in the budget.
   - Carried over: gamma=0.1 (Nystroem kernel), C=1 (via alpha = 1 / (C * n_rows)),
     class_weight=None.
   - Why SGD and not LinearSVC: liblinear copies dense input into a sparse structure (~16 bytes per
     value), which ran out of memory at 300 components x 608k rows. The first attempt with 300
     components also failed with a 1.36 GiB allocation inside Nystroem.transform, so the map is
     now applied in 50k-row chunks and uses 150 components by default.
   - Measured (full data, test set): PR-AUC 0.457, F1 0.515, ~26 s. The notebook's exact SVC
     scored 0.482 PR-AUC / 0.528 F1 on validation, so the approximation costs roughly 0.02-0.03
     PR-AUC. More components (JAYDEN_SVC_COMPONENTS=300) should close part of the gap at the cost
     of memory and time; not tested.
   - Known shortcut: CalibratedClassifierCV uses ordinary 3-fold CV, so one customer can appear in
     several calibration folds (the shared split is customer-grouped). It only affects the 2
     parameters of the Platt sigmoid, not the SVM itself.

3. KNN: all 608k training rows are kept, but features are projected to a few dimensions with
   TruncatedSVD and queried with a kd-tree. k=31, distance weighting and Manhattan (p=1) are the
   notebook's tuned values.
   - Why: KNN prediction cost is (training rows x scored rows). Exact KNN, or a kd-tree in 16
     dimensions, took ~247 s to score validation + test, on its own enough to break the budget.
   - Measured with knn_speed_check.py (PR-AUC on a 30k validation sample; full-scoring time is an
     estimate for validation + test):
         SVD dims   est. scoring   PR-AUC
            16         ~259 s       0.529   <- matches the notebook (full run: 0.526 test / 247 s)
            12         ~129 s       0.473
             8          ~53 s       0.471
             6          ~25 s       0.464   <- default
     Query time is driven by the number of dimensions, and there is a sharp accuracy drop between
     16 and 12 dimensions (SVD keeps directions of high variance, which are not necessarily the
     fraud-relevant ones; which features sit in the dropped directions was not investigated).
   - Tried and rejected: (a) keeping only 30% of the non-fraud training rows: no speed-up (query
     time did not fall) and no accuracy gain; (b) selecting the top-k features by ANOVA F-score
     instead of SVD: not better at equal speed (best case, 12 features: ~71 s / 0.485); (c)
     SVD after selecting 20 or 12 features: 0.446-0.479 at 31-63 s.
   - Consequence: at the default 6 dimensions KNN is about as accurate as the SVC (~0.46 PR-AUC),
     so much of the notebook's KNN gain (0.401 -> 0.519 on validation) is given back to meet the
     ETL budget. For the accurate model, run once outside the ETL with
         JAYDEN_KNN_COMPONENTS=16 python -m src.models.jayden_models --batch-tag compare16
     (~4-5 min). The dimension count is logged as the MLflow param svd__n_components.

4. Not changed: the shared split, the threshold rule (best F1 on validation), the metrics, and the
   MLflow logging conventions (cloudpickle, input_example, tags).
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.cleaning import clean_all, load_raw
from src.evaluation import RANDOM_STATE, best_f1_threshold, evaluate, split_table
from src.features import FEATURES, build_model_table, make_preprocessor

OWNER = "jayden"
EXPERIMENT = "spbuy-fraud-detection"

# Tuned settings from notebook 02 (customer-grouped grid searches on the base data)
SVC_PARAMS = dict(C=1.0, gamma=0.1, class_weight=None)
SVC_N_COMPONENTS = int(os.getenv("JAYDEN_SVC_COMPONENTS", "150"))   # Nystroem landmarks (memory vs fidelity)
KNN_PARAMS = dict(n_neighbors=31, weights="distance", p=1)
KNN_SVD_COMPONENTS = int(os.getenv("JAYDEN_KNN_COMPONENTS", "6"))   # speed vs accuracy: see note 3 above
CHUNK_ROWS = 50_000             # rows per block when applying Nystroem / SVD (keeps memory low)

# Why each model has these settings (logged as an MLflow tag for the "diagnose & optimise" marks)
DIAGNOSIS = {
    "v2_svc_rbf": (
        "Base RBF-SVC (C=1, gamma=scale, balanced) was slow (~120 s fit on a 20k sample, ~155 s to score "
        "validation) and weak on unknown/antfinancial/cybersource payments and TH orders (recall 0.23-0.38). "
        "Grid search (customer-grouped CV on PR-AUC) chose C=1, gamma=0.1, class_weight=None."),
    "v2_knn": (
        "Base KNN (k=5, uniform, Euclidean) gave only 6 distinct probabilities (73% of validation rows at p=0), "
        "so the ranking was coarse and threshold tuning had little to work with. Grid search chose k=31, distance "
        "weighting, Manhattan (p=1): larger k smooths the vote, distance weighting down-weights far neighbours. "
        "Validation PR-AUC 0.401 -> 0.519 in the notebook."),
}

# How the ETL version differs from the notebook model and why (logged as an MLflow tag, see module notes)
NOTEBOOK_DEVIATION = {
    "v2_svc_rbf": (
        "Exact RBF-SVC is O(n^2) and cannot train on the full 608k-row training set inside the 3-min ETL. "
        "Same tuned C/gamma, but the RBF kernel is approximated with Nystroem + linear SVM (SGD) + Platt "
        "calibration, trained on all rows (~26 s). Measured test PR-AUC 0.457 vs 0.482 validation for the exact "
        "notebook model."),
    "v2_knn": (
        "Exact KNN / 16-dim kd-tree took ~247 s to score validation + test (PR-AUC 0.526). To fit the ETL budget "
        "features are reduced with TruncatedSVD; 6 dims ~25 s but PR-AUC ~0.46 (8 dims ~53 s / 0.47; 12 ~129 s / "
        "0.47; 16 ~259 s / 0.53). Undersampling non-fraud rows and ANOVA feature selection were tried and did "
        "not beat SVD at equal speed."),
}


VERSIONS = ("v2_svc_rbf", "v2_knn")

# Not a team champion (the other members' models won the Scrum comparison), but kept so PBI-20 tooling that
# looks for BEST_VERSION still works: PR-AUC of the two is about equal (0.457 vs ~0.46), and the SVC's cost
# grows roughly linearly with rows whereas KNN scoring cost grows with training rows x queries.
BEST_VERSION = "v2_svc_rbf"


def _load_env() -> None:
    """Read MLFLOW_TRACKING_URI etc. from the repo's .env (if python-dotenv is installed).

    Called inside train_and_log so the script, notebooks and the ETL all pick up .env.
    load_dotenv() never overwrites variables that are already set in the environment.
    """
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass


def build_models(n_features: int, n_rows: int) -> dict[str, tuple]:
    """Jayden's two tuned versions as (front_step, classifier).

    front_step is an optional ("name", transformer) applied to the preprocessed matrix before the
    classifier (Nystroem for the SVC, SVD for KNN). The preprocessor itself is shared and fitted once.
    """
    # Linear SVM on the Nystroem features. SGD hinge loss with alpha = 1 / (C * n_rows) is the standard
    # equivalent of an SVM with penalty C; used instead of LinearSVC to avoid liblinear's memory blow-up.
    svc_clf = CalibratedClassifierCV(
        SGDClassifier(loss="hinge", penalty="l2", alpha=1.0 / (SVC_PARAMS["C"] * n_rows),
                      class_weight=SVC_PARAMS["class_weight"], max_iter=30, tol=1e-3,
                      random_state=RANDOM_STATE),
        method="sigmoid", cv=3)   # CV is not customer-grouped; only affects the Platt sigmoid (see note 2)
    svc = (("nys", Nystroem(kernel="rbf", gamma=SVC_PARAMS["gamma"], n_components=SVC_N_COMPONENTS,
                            random_state=RANDOM_STATE)), svc_clf)

    reduce_dims = 0 < KNN_SVD_COMPONENTS < n_features
    if not reduce_dims:
        print(f"{OWNER}: KNN without dimensionality reduction (JAYDEN_KNN_COMPONENTS={KNN_SVD_COMPONENTS}, "
              f"{n_features} features) - exact KNN scoring will be very slow")
    knn_front = ("svd", TruncatedSVD(n_components=KNN_SVD_COMPONENTS, random_state=RANDOM_STATE)) \
        if reduce_dims else None
    # kd-tree only pays off in few dimensions (hence the SVD above); "auto" otherwise
    knn_clf = KNeighborsClassifier(algorithm="kd_tree" if reduce_dims else "auto", n_jobs=-1, **KNN_PARAMS)
    return {"v2_svc_rbf": svc, "v2_knn": (knn_front, knn_clf)}


def _transform_chunked(transformer, Z, chunk: int = CHUNK_ROWS) -> np.ndarray:
    """transformer.transform(Z) in row blocks, written into one preallocated array (low peak memory)."""
    out = None
    for i in range(0, Z.shape[0], chunk):
        block = np.asarray(transformer.transform(Z[i:i + chunk]))
        if out is None:
            out = np.empty((Z.shape[0], block.shape[1]), dtype=block.dtype)
        out[i:i + chunk] = block
    return out


def _logged_params(version: str, n_features_in: int, n_rows: int) -> dict:
    """Loggable hyper-parameters, taken from the same constants the models are built from."""
    if version == "v2_svc_rbf":
        return {"algorithm": "Nystroem(rbf)+SGD-hinge linear SVM+Platt", "clf__C": SVC_PARAMS["C"],
                "clf__gamma": SVC_PARAMS["gamma"], "clf__class_weight": str(SVC_PARAMS["class_weight"]),
                "clf__alpha": 1.0 / (SVC_PARAMS["C"] * n_rows), "nystroem__n_components": SVC_N_COMPONENTS,
                "calibration__method": "sigmoid", "calibration__cv": 3}
    return {"algorithm": "KNeighborsClassifier", **{f"clf__{k}": v for k, v in KNN_PARAMS.items()},
            "svd__n_components": KNN_SVD_COMPONENTS if 0 < KNN_SVD_COMPONENTS < n_features_in else 0}


def train_and_log(table: pd.DataFrame, batch_tag: str = "base",
                  versions: list[str] | None = None) -> dict[str, dict]:
    """Train Jayden's versions on one modelling table; log to MLflow if MLFLOW_TRACKING_URI is set.

    Returns {version: metrics}. The ETL pipeline (PBI-20) calls this to retrain on old + new data.
    versions limits which versions are trained (default: both), e.g. versions=["v2_knn"]. The shared
    preprocessing (~5 s) is still done once, whichever versions are selected.
    """
    unknown = [v for v in (versions or []) if v not in VERSIONS]
    if unknown:
        raise ValueError(f"{OWNER}: unknown version(s) {unknown}; choose from {list(VERSIONS)}")
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_table(table)

    _load_env()
    use_mlflow = bool(os.getenv("MLFLOW_TRACKING_URI"))
    if use_mlflow:
        import mlflow
        import mlflow.sklearn
        # a URI copied from the browser may end in "/#/": strip it so every entry point behaves the same
        mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"].split("#")[0].rstrip("/"))
        mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT", EXPERIMENT))

    # Shared preprocessing: fit once on train, transform each split once, reuse for both models
    t0 = time.time()
    prep = make_preprocessor(scale=True)
    Z_tr = prep.fit_transform(X_tr)
    Z_va, Z_te = prep.transform(X_va), prep.transform(X_te)
    prep_seconds = time.time() - t0
    print(f"{OWNER}: shared preprocessing {prep_seconds:.1f}s, {Z_tr.shape[1]} features, {Z_tr.shape[0]:,} train rows")

    results: dict[str, dict] = {}
    for version, (front, clf) in build_models(Z_tr.shape[1], Z_tr.shape[0]).items():
        if versions is not None and version not in versions:
            continue
        start = time.time()
        if front is not None:
            front[1].fit(Z_tr)
            A_tr, A_va, A_te = (_transform_chunked(front[1], Z) for Z in (Z_tr, Z_va, Z_te))
        else:
            A_tr, A_va, A_te = Z_tr, Z_va, Z_te
        clf.fit(A_tr, y_tr)
        threshold = best_f1_threshold(y_va, clf.predict_proba(A_va)[:, 1])
        metrics = evaluate(y_te, clf.predict_proba(A_te)[:, 1], threshold)
        # fit + scoring validation and test (same definition as teammates); shared prep timed separately
        metrics["train_seconds"] = time.time() - start
        metrics["prep_seconds"] = prep_seconds
        results[version] = metrics
        print(f"{OWNER}_{version}_{batch_tag}: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        del A_tr, A_va, A_te

        if use_mlflow:
            # full pipeline (already-fitted preprocessor [+ Nystroem/SVD] + fitted classifier)
            # so it predicts on raw tables
            model = Pipeline([("prep", prep)] + ([front] if front is not None else []) + [("clf", clf)])
            with mlflow.start_run(run_name=f"{OWNER}_{version}_{batch_tag}"):
                mlflow.set_tags({"owner": OWNER, "version": version, "batch_tag": batch_tag,
                                 "pbi": "PBI-07/PBI-08", "diagnosis": DIAGNOSIS[version],
                                 "notebook_deviation": NOTEBOOK_DEVIATION[version]})
                mlflow.log_params({**_logged_params(version, Z_tr.shape[1], Z_tr.shape[0]),
                                   "features": len(FEATURES),
                                   "split": "GroupShuffleSplit by customer_id, 64/16/20 train/val/test",
                                   "n_train": len(X_tr), "n_val": len(X_va), "n_test": len(X_te)})
                mlflow.log_metrics(metrics)
                # artifact_path works in MLflow 2 and 3; cloudpickle because newer clients
                # reject this pipeline with the default "skops" format
                mlflow.sklearn.log_model(model, artifact_path="model", serialization_format="cloudpickle",
                                         input_example=X_te.head(5))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Jayden's fraud models (PBI-07/08).")
    parser.add_argument("--data-dir", default=os.getenv("DATA_DIR", "data/raw"))
    parser.add_argument("--suffix", default="base", help="e.g. base -> customers_base.csv")
    parser.add_argument("--batch-tag", default="base", help="label for MLflow run names")
    parser.add_argument("--versions", nargs="+", choices=VERSIONS, default=None,
                        help="train only these versions (default: all)")
    args = parser.parse_args()

    _load_env()

    table = build_model_table(*clean_all(*load_raw(args.data_dir, suffix=args.suffix)))
    print(f"Modelling table: {len(table):,} rows")
    results = train_and_log(table, batch_tag=args.batch_tag, versions=args.versions)
    print(pd.DataFrame(results).T.round(4).to_string())


if __name__ == "__main__":
    main()
