# Reproducibility Record

Project folder: `E:\CSE383_HUMAN_ACTIVITY_CLASSIFICATION`  |  Track S  |  Frozen candidate: **SVM_RBF**

## 1. Frozen run identity

| Item | Value |
|---|---|
| Frozen run (UTC) | 2026-12-13T00:42:40+00:00 (02:46:38 +02:00 local, per `FREEZE_RECORD.txt`) |
| Git commit | `0fedc8a0c6054a47045598bafc4c8e8de0b2e7dd` |
| Status | Pipeline PASS; dataset validation PASS; **17 automated tests passed** |
| Platform | Windows-10-10.0.19045-SP0 |
| Python | 3.11.9 (supported range for the pins: CPython 3.11 to 3.13, 64-bit) |

## 2. Dependency pins (`requirements.txt`)

```
numpy==2.4.6
pandas==3.0.5
scikit-learn==1.9.1
matplotlib==3.11.2
joblib==1.6.0
pytest==9.1.1
```

`numpy==2.5.x` needs Python 3.12 or newer, which is why 2.4.6 is pinned for Python 3.11. Optional report-rebuild tools are in `submission/requirements-report.txt`.

## 3. Dataset

- Source: https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones (DOI 10.24432/C54S4K), licence CC BY 4.0.
- Dataset SHA-256: `ed17e2629b33d7342034c5155390d248fab9a679dac220c37048ac6dc11a4c9b`. This is the project's own hash over the nine required files (sorted relative path plus bytes, `src/metadata.py`), not the hash of the ZIP.
- Identity: 10,299 windows; 561 features; 6 classes; 30 participants.

## 4. Setup and exact commands (Windows)

```bat
cd /d E:\CSE383_HUMAN_ACTIVITY_CLASSIFICATION
:: 1. Download the official UCI ZIP and extract the folder "UCI HAR Dataset" into data\raw\
::    so that data\raw\UCI HAR Dataset\features.txt exists.
setup.bat
run.bat
```

`run.bat` runs: dataset validation -> pipeline (train, tune, evaluate, figures, manifest) -> `pytest`. It exits non-zero on any failure and ends with
`FINAL STATUS: PASS` or `HOLD`. If `.venv` was built with another Python, delete the `.venv` folder and rerun `setup.bat`.

Individual steps:

```bat
.venv\Scripts\python.exe -m src.validation
.venv\Scripts\python.exe -m src.train
.venv\Scripts\python.exe -m pytest -q
```

Note: running `run.bat` again **overwrites** `outputs/`, `models/` and `reports/`. To preserve the frozen artifacts, work on a copy of the folder or keep the archive.

## 5. Train/test split and cross-validation

- Official split preserved: 7,352 training windows (21 participants) and 2,947 test windows (9 participants: 2, 4, 9, 10, 12, 13, 18, 20, 24). No participant appears in both.
- Tuning: `GridSearchCV`, scoring `f1_macro`, `GroupKFold(n_splits=3)` grouped by participant (deterministic, no shuffling), **training data only**. Model selection by CV score; the test set is used once afterwards.

## 6. Random seeds

Seed **42** for NumPy, DecisionTreeClassifier, RandomForestClassifier and SVC. GroupKFold needs no seed. A test runs the pipeline twice and compares predictions (`tests/test_pipeline.py::test_pipeline_reproducible`).

## 7. Final model configurations (`outputs/run_manifest.json`)

| Model | Selected hyper-parameters | CV macro-F1 (train only) |
|---|---|---|
| Dummy | strategy = most_frequent | 0.0535 |
| DecisionTree | max_depth = 10, min_samples_leaf = 5 | 0.8261 |
| KNN | n_neighbors = 9, weights = distance | 0.8554 |
| RandomForest | n_estimators = 200, max_depth = 20, min_samples_leaf = 1 | 0.8822 |
| SVM_RBF | C = 10, gamma = 0.001 (kernel rbf, other parameters default) | 0.9042 |

Every model is `Pipeline([StandardScaler, classifier])`.

## 8. Frozen test results (`outputs/model_comparison.csv`)

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| SVM_RBF | 0.955209 | 0.954598 |
| RandomForest | 0.927044 | 0.925151 |
| KNN | 0.890736 | 0.887833 |
| DecisionTree | 0.871395 | 0.868988 |
| Dummy | 0.182219 | 0.051378 |

## 9. Output locations

| Path | Content |
|---|---|
| `outputs/` | `model_comparison.csv`, `classification_reports.json`, `confusion_matrices.json`, `predictions.csv`, `test_metrics.json`, `run_manifest.json`, `dataset_validation.json` |
| `models/best_model.joblib` | Fitted SVM_RBF pipeline |
| `reports/` | `final_report.md`, `figures/`, `tables/` |
| `submission/` | Technical report (PDF, Markdown), figures, dashboard, evidence matrix, logs, audit |
| `FREEZE_RECORD.txt` | Freeze summary |
| `submission/frozen_artifacts.sha256` | SHA-256 of every frozen artifact (check with `sha256sum -c`) |

## 10. Rebuilding the submission documents (optional)

```bat
.venv\Scripts\python.exe -m pip install -r submission\requirements-report.txt
.venv\Scripts\python.exe submission\scripts\make_figures.py
.venv\Scripts\python.exe submission\scripts\build_report.py
.venv\Scripts\python.exe submission\scripts\build_dashboard.py
.venv\Scripts\python.exe submission\scripts\build_evidence_matrix.py
```

These scripts only read the frozen artifacts; they never train or evaluate a model.

## 11. Cross-validation fold variability (done; reproducible)

```bat
.venv\Scripts\python.exe submission\scripts\cv_fold_variability.py
```

It reads only the three training files, reuses the frozen parameters and folds, verifies that its fold means equal the frozen `cv_f1_macro` (exit code 2 if not), and writes
`submission/tables/cv_fold_scores.csv` and `cv_fold_summary.csv`. The values in `submission/tables/` were supplied by the students (SUBMISSION_VALUES.txt) and are used by the report and dashboard; re-running the command reproduces them. After any change, rebuild the report, dashboard and evidence matrix.

## 12. Known limitations

One official split and one seed; nine test participants; three CV folds; small hyper-parameter grids with several selected values on grid edges; the dataset authors' own feature normalisation cannot be audited;
one phone model and body position; results can differ slightly with other library versions; the assistant verified installs and the synthetic-data pipeline on Linux, while the real-data Windows run was done by the students.
