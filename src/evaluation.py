"""
Shared data split and evaluation metrics for the SP-buy fraud project (PBI-06).

EVERYONE imports these so all models are compared on the same split and the same metrics:

    from src.evaluation import split_table, best_f1_threshold, evaluate
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_table(table)

`table` is the output of src.features.build_model_table(), so the ETL can pass it new data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit

from src.features import FEATURES, TARGET

RANDOM_STATE = 42
GROUP_COL = "customer_id"
TEST_SIZE = 0.2   # 20% test; of the remaining 80%, 20% is validation -> 64 / 16 / 20


def split_table(table: pd.DataFrame, random_state: int = RANDOM_STATE):
    """Split a model table into train / validation / test (64% / 16% / 20%), by customer.

    The same customer never appears in two sets: customer-level columns repeat on every
    order, so a plain random split would leak. Validation is used to choose the decision
    threshold; test is only used for the final reported numbers.

    Returns X_tr, X_va, X_te, y_tr, y_va, y_te.
    """
    X, y, groups = table[FEATURES], table[TARGET], table[GROUP_COL]

    outer = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=random_state)
    trval, te = next(outer.split(X, y, groups))
    X_tv, y_tv, g_tv = X.iloc[trval], y.iloc[trval], groups.iloc[trval]

    inner = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=random_state)
    tr, va = next(inner.split(X_tv, y_tv, g_tv))

    return (X_tv.iloc[tr], X_tv.iloc[va], X.iloc[te],
            y_tv.iloc[tr], y_tv.iloc[va], y.iloc[te])


def best_f1_threshold(y_true, proba) -> float:
    """Probability cut-off (0.05-0.95) that maximises F1. Call it on the VALIDATION set."""
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y_true, proba >= t) for t in grid]
    return float(grid[int(np.argmax(scores))])


def evaluate(y_true, proba, threshold: float) -> dict:
    """Metrics for the fraud class. PR-AUC and ROC-AUC are threshold-free; the rest use `threshold`."""
    pred = proba >= threshold
    return {
        "pr_auc": float(average_precision_score(y_true, proba)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "recall": float(recall_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred)),
        "threshold": float(threshold),
    }