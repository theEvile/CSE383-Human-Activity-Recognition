import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from src.data_loader import load_dataset
from src.preprocessing import build_pipeline
from src.train import MODEL_NAMES, run_pipeline

from .conftest import SYN_DIMS


def test_no_preprocessing_leakage(synthetic_dataset):
    d = load_dataset(synthetic_dataset)
    pipe = build_pipeline(DummyClassifier()).fit(d.X_train, d.y_train)
    scaler = pipe.named_steps["scale"]
    assert np.allclose(scaler.mean_, d.X_train.mean(axis=0))
    assert not np.allclose(scaler.mean_, np.vstack([d.X_train, d.X_test]).mean(axis=0))
    expected = (d.X_test - d.X_train.mean(axis=0)) / d.X_train.std(axis=0)
    assert np.allclose(pipe[:-1].transform(d.X_test), expected)


def test_final_model_scaler_fit_on_train_only(pipeline_run, synthetic_dataset):
    d = load_dataset(synthetic_dataset)
    model = joblib.load(pipeline_run["root"] / "models" / "best_model.joblib")
    assert np.allclose(model.named_steps["scale"].mean_, d.X_train.mean(axis=0))


def test_all_models_and_outputs(pipeline_run):
    root = pipeline_run["root"]
    assert pipeline_run["result"]["status"] == "PASS"
    cmp_df = pd.read_csv(root / "outputs" / "model_comparison.csv")
    assert set(cmp_df["model"]) == set(MODEL_NAMES)
    for f in ["model_comparison.csv", "classification_reports.json", "confusion_matrices.json",
              "predictions.csv", "test_metrics.json", "run_manifest.json"]:
        assert (root / "outputs" / f).is_file(), f
    assert (root / "models" / "best_model.joblib").is_file()
    figs = list((root / "reports" / "figures").glob("*.png"))
    assert len(figs) >= 10
    assert (root / "reports" / "final_report.md").is_file()


def test_manifest_contents(pipeline_run):
    import json

    m = json.loads((pipeline_run["root"] / "outputs" / "run_manifest.json").read_text())
    for k in ["timestamp_utc", "git_commit_sha", "environment", "dataset", "seeds", "models", "test_metrics"]:
        assert k in m
    assert len(m["dataset"]["sha256"]) == 64
    assert m["environment"]["dependencies"]["scikit-learn"]


def test_pipeline_reproducible(pipeline_run, synthetic_dataset, tmp_path):
    run_pipeline(synthetic_dataset, tmp_path, fast=True, dims=SYN_DIMS, log=lambda *_: None)
    a = pd.read_csv(pipeline_run["root"] / "outputs" / "predictions.csv")
    b = pd.read_csv(tmp_path / "outputs" / "predictions.csv")
    pd.testing.assert_frame_equal(a, b)
    ca = pd.read_csv(pipeline_run["root"] / "outputs" / "model_comparison.csv").drop(columns="fit_seconds")
    cb = pd.read_csv(tmp_path / "outputs" / "model_comparison.csv").drop(columns="fit_seconds")
    pd.testing.assert_frame_equal(ca, cb)
