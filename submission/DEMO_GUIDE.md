# Demo Guide - Frozen Final Candidate

**Status: prepared, not yet delivered.** No demo has taken place; no separate slide presentation is planned. The brief asks for the **frozen final candidate** to be demonstrated in W15. Do not retrain or change parameters before or during the demo.
Practise this once on the exact machine you will use.

## Before the demo (10 minutes)

1. Open the project in `E:\CSE383_HUMAN_ACTIVITY_CLASSIFICATION`. Keep a copy of the frozen `outputs/`, `models/`, `reports/` folders (re-running `run.bat` overwrites them).
2. Confirm the dataset is at `data\raw\UCI HAR Dataset\features.txt` and `.venv` exists (`setup.bat` if not).
3. Have open: `submission\Technical_Report.pdf`, `submission\dashboard\index.html`, a terminal in the project folder.

## Suggested flow (about 8 to 10 minutes; adjust to the instructor's time limit)

| Step | Action | What to say / show |
|---|---|---|
| 1 | Open the dashboard (double-click `submission\dashboard\index.html`) | Problem, six classes, dataset identity, licence. It classifies the activity of a sensor window; it does not predict the future. |
| 2 | Show validation | Run `.venv\Scripts\python.exe -m src.validation` -> `VALIDATION PASS`, dimensions, SHA-256 `ed17e262...4c9b`. |
| 3 | Show the protocol | `src\train.py`: scaler inside Pipeline, `GroupKFold` by participant, tuning on training data only. |
| 4 | Show the result table | Dashboard "All-model comparison": SVM_RBF 0.9552 accuracy, 0.9546 macro-F1; baseline 0.1822 / 0.0514. |
| 5 | Show the confusion matrix | Switch the dashboard selector to SVM_RBF, then DecisionTree; point to SITTING -> STANDING. |
| 6 | Show reproducibility | `outputs\run_manifest.json` (commit, versions, seeds, parameters). Run the tests: `.venv\Scripts\python.exe -m pytest -q` -> 17 passed. |
| 7 | State limitations | Nine test participants, one split, 3-fold CV spread is indicative only, syllabus confirmation, LO3 not demonstrated. |

## Optional full re-run (several minutes; overwrites outputs; skip if time is short)

```bat
run.bat
```

Compare `FINAL STATUS: PASS` and the test table with `FREEZE_RECORD.txt`. Results should match the frozen numbers on the same library versions; if they differ, say so and show the manifest versions.

## Live modification / diagnosis ideas (each student prepares one, see DEFENCE_QA.md)

- Change the KNN `n_neighbors` grid in a **copy** and explain what must NOT be done (never pick k by looking at test scores).
- Break the participant separation on a synthetic copy and show that the validator stops the run.
- Explain what happens if the scaler is fitted on train+test (leakage) and point to the test that guards it.

## If something fails

Say what failed and show the evidence you do have (frozen artifacts, dashboard, report). Do not edit results to make the demo pass.
