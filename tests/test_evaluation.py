import json

import numpy as np
import pandas as pd

from src.data_loader import CLASS_NAMES, NAME_TO_ID
from src.evaluate import compute_metrics, confusion, confusion_pairs


def test_confusion_matrix_dimensions_and_labels():
    y_true = [1, 2, 3, 4, 5, 6, 6]
    y_pred = [1, 2, 3, 4, 5, 6, 5]
    cm = confusion(y_true, y_pred)
    assert cm.shape == (6, 6)
    assert cm.sum() == 7 and cm[5, 4] == 1


def test_metrics_consistency_with_confusion_matrix():
    rng = np.random.default_rng(0)
    y_true = rng.integers(1, 7, 200)
    y_pred = np.where(rng.random(200) < 0.7, y_true, rng.integers(1, 7, 200))
    cm = confusion(y_true, y_pred)
    m = compute_metrics(y_true, y_pred)
    assert np.isclose(m["accuracy"], np.trace(cm) / cm.sum())
    prec = np.diag(cm) / cm.sum(axis=0)
    rec = np.diag(cm) / cm.sum(axis=1)
    f1 = 2 * prec * rec / (prec + rec)
    assert np.isclose(m["f1_macro"], f1.mean())
    assert np.isclose(m["f1_weighted"], (f1 * cm.sum(axis=1)).sum() / cm.sum())


def test_confusion_pairs_sorted_and_off_diagonal():
    cm = np.zeros((6, 6), dtype=int)
    np.fill_diagonal(cm, 10)
    cm[3, 4] = 5
    cm[4, 3] = 2
    df = confusion_pairs(cm)
    assert list(df["count"]) == [5, 2]
    assert df.iloc[0]["true_activity"] == "SITTING" and df.iloc[0]["predicted_as"] == "STANDING"


def test_saved_outputs_match_predictions(pipeline_run):
    out = pipeline_run["root"] / "outputs"
    pred = pd.read_csv(out / "predictions.csv")
    metrics = json.loads((out / "test_metrics.json").read_text())["models"]
    cms = json.loads((out / "confusion_matrices.json").read_text())
    reports = json.loads((out / "classification_reports.json").read_text())
    y_true = pred["y_true"].map(NAME_TO_ID).to_numpy()
    for name, m in metrics.items():
        y_pred = pred[f"pred_{name}"].map(NAME_TO_ID).to_numpy()
        recomputed = compute_metrics(y_true, y_pred)
        for k, v in recomputed.items():
            assert np.isclose(m[k], v), (name, k)
        cm = np.array(cms[name]["matrix"])
        assert cm.shape == (6, 6) and cm.sum() == len(pred)
        assert cms[name]["labels"] == CLASS_NAMES
        assert np.array_equal(cm, confusion(y_true, y_pred))
        assert set(CLASS_NAMES) <= set(reports[name])
