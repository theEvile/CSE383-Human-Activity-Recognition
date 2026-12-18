"""Training + full pipeline orchestration.  Run: python -m src.train"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import visualization as viz
from .data_loader import ACTIVITY_LABELS, CLASS_NAMES, PROJECT_ROOT, default_dataset_dir
from .evaluate import confusion_pairs, evaluate_model, write_final_report
from .metadata import environment_info, git_commit_sha, utc_now, write_json
from .preprocessing import build_pipeline, unique_feature_names
from .validation import OFFICIAL_DIMS, ValidationError, validate_dataset

SEED = 42
CV_FOLDS = 3
MODEL_NAMES = ["Dummy", "DecisionTree", "KNN", "RandomForest", "SVM_RBF"]


def model_specs(seed=SEED, fast=False) -> dict:
    """name -> (pipeline, param_grid). Grid keys use the 'clf__' prefix."""
    if fast:
        grids = {
            "DecisionTree": {"clf__max_depth": [5, None]},
            "KNN": {"clf__n_neighbors": [3, 5]},
            "RandomForest": {"clf__n_estimators": [20]},
            "SVM_RBF": {"clf__C": [1]},
        }
    else:
        grids = {
            "DecisionTree": {"clf__max_depth": [5, 10, 20, None], "clf__min_samples_leaf": [1, 5]},
            "KNN": {"clf__n_neighbors": [3, 5, 9], "clf__weights": ["uniform", "distance"]},
            "RandomForest": {"clf__n_estimators": [200], "clf__max_depth": [None, 20], "clf__min_samples_leaf": [1, 2]},
            "SVM_RBF": {"clf__C": [1, 10], "clf__gamma": ["scale", 0.001]},
        }
    return {
        "Dummy": (build_pipeline(DummyClassifier(strategy="most_frequent")), {}),
        "DecisionTree": (build_pipeline(DecisionTreeClassifier(random_state=seed)), grids["DecisionTree"]),
        "KNN": (build_pipeline(KNeighborsClassifier()), grids["KNN"]),
        "RandomForest": (
            build_pipeline(RandomForestClassifier(random_state=seed, n_jobs=1)),
            grids["RandomForest"],
        ),
        "SVM_RBF": (build_pipeline(SVC(kernel="rbf", random_state=seed)), grids["SVM_RBF"]),
    }


def tune_and_fit(X, y, groups, seed=SEED, fast=False, n_jobs=-1, log=print) -> dict:
    """Tune on TRAIN ONLY with subject-grouped CV. Test data is never touched here."""
    results = {}
    for name, (pipe, grid) in model_specs(seed, fast).items():
        t0 = time.time()
        gs = GridSearchCV(
            pipe, grid or {}, scoring="f1_macro", cv=GroupKFold(n_splits=CV_FOLDS),
            n_jobs=n_jobs, refit=True,
        )
        gs.fit(X, y, groups=groups)
        secs = time.time() - t0
        results[name] = {
            "estimator": gs.best_estimator_,
            "best_params": gs.best_params_,
            "cv_f1_macro": float(gs.best_score_),
            "fit_seconds": round(secs, 2),
        }
        log(f"  [{name}] cv_f1_macro={gs.best_score_:.4f} params={gs.best_params_} ({secs:.1f}s)")
    return results


def select_best(results: dict) -> str:
    """Model selection uses cross-validation scores from training data only."""
    return max(results, key=lambda n: results[n]["cv_f1_macro"])


def run_pipeline(dataset_dir=None, root=PROJECT_ROOT, seed=SEED, fast=False, dims=None, log=print) -> dict:
    root = Path(root)
    dataset_dir = Path(dataset_dir) if dataset_dir else default_dataset_dir(PROJECT_ROOT)
    out, models_dir = root / "outputs", root / "models"
    figs, tabs = root / "reports" / "figures", root / "reports" / "tables"
    for p in (out, models_dir, figs, tabs):
        p.mkdir(parents=True, exist_ok=True)

    log("[1/6] Validating dataset")
    data, vreport = validate_dataset(dataset_dir, **(dims or OFFICIAL_DIMS))
    write_json(vreport, out / "dataset_validation.json")

    np.random.seed(seed)
    log("[2/6] Tuning and fitting models (training data only)")
    results = tune_and_fit(data.X_train, data.y_train, data.subj_train, seed, fast,
                           n_jobs=1 if fast else -1, log=log)
    best_name = select_best(results)

    log("[3/6] Evaluating on the official test split")
    evals = {n: evaluate_model(r["estimator"], data.X_test, data.y_test) for n, r in results.items()}

    rows = []
    for n, r in results.items():
        rows.append({"model": n, **evals[n]["metrics"], "cv_f1_macro": r["cv_f1_macro"],
                     "best_params": str(r["best_params"]), "fit_seconds": r["fit_seconds"]})
    comparison = pd.DataFrame(rows).sort_values("f1_macro", ascending=False).reset_index(drop=True)

    log("[4/6] Saving outputs")
    comparison.to_csv(out / "model_comparison.csv", index=False)
    comparison.to_csv(tabs / "model_comparison.csv", index=False)
    write_json({n: e["report"] for n, e in evals.items()}, out / "classification_reports.json")
    write_json({n: {"labels": CLASS_NAMES, "matrix": e["cm"].tolist()} for n, e in evals.items()},
               out / "confusion_matrices.json")
    write_json({"best_model_by_cv": best_name, "models": {n: e["metrics"] for n, e in evals.items()}},
               out / "test_metrics.json")

    pred = pd.DataFrame({
        "row": np.arange(len(data.y_test)),
        "subject": data.subj_test,
        "y_true": [ACTIVITY_LABELS[v] for v in data.y_test],
    })
    for n, e in evals.items():
        pred[f"pred_{n}"] = [ACTIVITY_LABELS[int(v)] for v in e["y_pred"]]
    pred.to_csv(out / "predictions.csv", index=False)

    joblib.dump(results[best_name]["estimator"], models_dir / "best_model.joblib")

    best_pairs = confusion_pairs(evals[best_name]["cm"])
    best_pairs.to_csv(tabs / "error_analysis_best_model.csv", index=False)
    all_pairs = {n: confusion_pairs(e["cm"]) for n, e in evals.items()}
    pd.concat([d.assign(model=n) for n, d in all_pairs.items()], ignore_index=True).to_csv(
        tabs / "error_analysis_all_models.csv", index=False)

    log("[5/6] Generating figures")
    names = unique_feature_names(data.feature_names)
    for n, e in evals.items():
        viz.plot_confusion_matrix(e["cm"], f"{n} - confusion matrix (test)", figs / f"confusion_matrix_{n}.png")
    viz.plot_all_confusion_matrices({n: e["cm"] for n, e in evals.items()}, figs / "confusion_matrices_all.png")
    viz.plot_model_comparison(comparison, figs / "model_comparison.png")
    viz.plot_per_class_f1({n: e["report"] for n, e in evals.items()}, figs / "per_class_f1.png")
    viz.plot_error_analysis(best_pairs, f"Most frequent confusions - {best_name}", figs / "error_analysis.png")
    for n, r in results.items():
        clf = r["estimator"].named_steps["clf"]
        if hasattr(clf, "feature_importances_"):
            imp = clf.feature_importances_
            viz.plot_feature_importance(imp, names, f"{n} - top 20 feature importances", figs / f"feature_importance_{n}.png")
            top = np.argsort(imp)[::-1][:20]
            pd.DataFrame({"feature": [names[i] for i in top], "importance": imp[top]}).to_csv(
                tabs / f"feature_importance_{n}.csv", index=False)

    log("[6/6] Writing report and manifest")
    required = ["model_comparison.csv", "classification_reports.json", "confusion_matrices.json",
                "predictions.csv", "test_metrics.json"]
    missing = [f"outputs/{f}" for f in required if not (out / f).is_file()]
    if not (models_dir / "best_model.joblib").is_file():
        missing.append("models/best_model.joblib")
    if set(evals) != set(MODEL_NAMES):
        missing.append("models executed: " + ",".join(sorted(set(MODEL_NAMES) - set(evals))))
    status = "PASS" if not missing else "HOLD"

    write_final_report(root / "reports" / "final_report.md", status, best_name, comparison, best_pairs, vreport)

    manifest = {
        "status": status,
        "status_issues": missing,
        "timestamp_utc": utc_now(),
        "git_commit_sha": git_commit_sha(root),
        "environment": environment_info(),
        "dataset": {"source": vreport["source"], "sha256": vreport["sha256"], "dimensions": vreport["dimensions"]},
        "seeds": {"global": seed, "numpy": seed, "decision_tree": seed, "random_forest": seed,
                  "svm": seed, "cv": f"GroupKFold(n_splits={CV_FOLDS}) by subject, deterministic"},
        "fast_mode": fast,
        "best_model_by_cv": best_name,
        "models": {n: {
            "best_params": r["best_params"],
            "cv_f1_macro": r["cv_f1_macro"],
            "fit_seconds": r["fit_seconds"],
            "classifier_params": r["estimator"].named_steps["clf"].get_params(),
        } for n, r in results.items()},
        "test_metrics": {n: e["metrics"] for n, e in evals.items()},
    }
    write_json(manifest, out / "run_manifest.json")
    if not (out / "run_manifest.json").is_file():
        manifest["status"] = status = "HOLD"
    return {"status": status, "issues": missing, "best_model": best_name, "comparison": comparison}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run the full HAR classification pipeline.")
    ap.add_argument("--dataset-dir", default=None)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--fast", action="store_true", help="Reduced grids (smoke test only).")
    args = ap.parse_args(argv)
    try:
        res = run_pipeline(args.dataset_dir, PROJECT_ROOT, args.seed, args.fast)
    except ValidationError as exc:
        print("VALIDATION FAIL")
        for i in exc.issues:
            print(f"  - {i}")
        print("FINAL STATUS: HOLD")
        return 1
    print(res["comparison"][["model", "accuracy", "f1_macro", "f1_weighted", "cv_f1_macro"]].to_string(index=False))
    print(f"Best model (by CV on train): {res['best_model']}")
    if res["issues"]:
        print("Issues: " + "; ".join(res["issues"]))
    print(f"FINAL STATUS: {res['status']}")
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
