"""Metrics, confusion matrices, error analysis and the final text report."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .data_loader import CLASS_IDS, CLASS_NAMES


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", labels=CLASS_IDS, zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", labels=CLASS_IDS, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", labels=CLASS_IDS, zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", labels=CLASS_IDS, zero_division=0)),
    }


def confusion(y_true, y_pred) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=CLASS_IDS)


def evaluate_model(model, X, y) -> dict:
    """All values come from real predictions of the fitted model."""
    y_pred = model.predict(X)
    return {
        "y_pred": y_pred,
        "metrics": compute_metrics(y, y_pred),
        "report": classification_report(
            y, y_pred, labels=CLASS_IDS, target_names=CLASS_NAMES, output_dict=True, zero_division=0
        ),
        "cm": confusion(y, y_pred),
    }


def confusion_pairs(cm: np.ndarray, top: int | None = None) -> pd.DataFrame:
    """Off-diagonal confusions sorted by count: which activities get mistaken for which."""
    rows = []
    for i, t in enumerate(CLASS_NAMES):
        total = int(cm[i].sum())
        for j, p in enumerate(CLASS_NAMES):
            if i != j and cm[i, j] > 0:
                rows.append(
                    {
                        "true_activity": t,
                        "predicted_as": p,
                        "count": int(cm[i, j]),
                        "pct_of_true_class": round(100.0 * cm[i, j] / total, 2) if total else 0.0,
                    }
                )
    df = pd.DataFrame(rows, columns=["true_activity", "predicted_as", "count", "pct_of_true_class"])
    df = df.sort_values(["count", "true_activity", "predicted_as"], ascending=[False, True, True]).reset_index(drop=True)
    return df.head(top) if top else df


def md_table(df: pd.DataFrame, digits: int = 4) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = [f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_final_report(path, status, best_name, comparison: pd.DataFrame, pairs: pd.DataFrame, vreport: dict) -> None:
    dims = vreport["dimensions"]
    cols = ["model", "accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "cv_f1_macro"]
    text = f"""# Final Report - Human Activity Recognition (CSE383)

**Run status: {status}**

## Dataset
- Source: {vreport['source']['url']} ({vreport['source']['license']})
- Train rows: {dims['train_rows']}, test rows: {dims['test_rows']}, features: {dims['n_features']}
- Dataset SHA-256: `{vreport['sha256']}`
- Official subject-disjoint train/test split preserved.

## Measured results (this run, held-out test set)
All numbers below were computed from this run's actual test-set predictions.
Hyperparameters were tuned with subject-grouped cross-validation on the training set only;
the best model (`{best_name}`) was selected by cross-validated macro-F1, not by test results.

{md_table(comparison[cols])}

## Most frequent confusions - best model (`{best_name}`)
{md_table(pairs.head(10)) if len(pairs) else 'No misclassifications.'}

## Measured vs. external published benchmarks
Everything in this report is measured by this project. No external published benchmark figure is
reproduced or claimed here. Published results for this dataset (see the original paper) used their own
protocols and must not be compared directly with the numbers above without checking the protocol.
"""
    from pathlib import Path

    Path(path).write_text(text, encoding="utf-8")
