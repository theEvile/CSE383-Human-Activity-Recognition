"""Technical report content. Every number is read from the frozen artifacts (read-only)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
STUDENTS = [("Mohamed Wessam", "246423"), ("Ramez Rafaat", "247585")]
DATE = "18 December 2026"
TITLE = "Human Activity Recognition Using Smartphone Sensors"
SUBTITLE = "Track S: Supervised Six-Class Classification on the UCI HAR Dataset"


def load():
    o = ROOT / "outputs"
    d = {
        "cmp": pd.read_csv(o / "model_comparison.csv"),
        "rep": json.loads((o / "classification_reports.json").read_text()),
        "cm": {k: np.array(v["matrix"]) for k, v in json.loads((o / "confusion_matrices.json").read_text()).items()},
        "val": json.loads((o / "dataset_validation.json").read_text()),
        "man": json.loads((o / "run_manifest.json").read_text()),
        "pred": pd.read_csv(o / "predictions.csv"),
        "err": pd.read_csv(ROOT / "reports" / "tables" / "error_analysis_best_model.csv"),
        "err_all": pd.read_csv(ROOT / "reports" / "tables" / "error_analysis_all_models.csv"),
        "fi_rf": pd.read_csv(ROOT / "reports" / "tables" / "feature_importance_RandomForest.csv"),
        "freeze": (ROOT / "FREEZE_RECORD.txt").read_text(),
        # verified training-only CV fold evidence (submission/tables, from SUBMISSION_VALUES.txt)
        "cvf": pd.read_csv(ROOT / "submission" / "tables" / "cv_fold_scores.csv"),
        "cvs": pd.read_csv(ROOT / "submission" / "tables" / "cv_fold_summary.csv").set_index("model"),
    }
    return d


def f4(x):
    return f"{x:.4f}"


def build(d):
    cmp_, rep, cm, val, man, pred = d["cmp"], d["rep"], d["cm"], d["val"], d["man"], d["pred"]
    best = man["best_model_by_cv"]
    c = cmp_.set_index("model")
    order = list(cmp_.sort_values("f1_macro", ascending=False)["model"])
    dims = val["dimensions"]
    sha = val["sha256"]
    commit = man["git_commit_sha"]
    deps = man["environment"]["dependencies"]
    pyv = man["environment"]["python_version"].split()[0]
    plat = man["environment"]["platform"]
    tr_c, te_c = val["class_counts_train"], val["class_counts_test"]
    tr_s, te_s = val["subjects"]["train"], val["subjects"]["test"]
    svm = rep[best]
    sp = man["models"][best]["classifier_params"]
    cmb = cm[best]
    n_test = dims["test_rows"]
    gap_svm_rf = c.loc[best, "accuracy"] - c.loc["RandomForest", "accuracy"]

    # per-subject accuracy from the FROZEN predictions file (descriptive, post hoc, no selection use)
    ps_rows = []
    for s, g in pred.groupby("subject"):
        row = [str(s), str(len(g))]
        for m in order:
            if m == "Dummy":
                continue
            row.append(f"{(g['y_true'] == g['pred_' + m]).mean():.3f}")
        ps_rows.append(row)
    ps_hdr = ["Subject", "Windows"] + [m for m in order if m != "Dummy"]
    ps_svm = pred.groupby("subject").apply(lambda g: (g["y_true"] == g["pred_" + best]).mean(), include_groups=False)

    sit_stand = {m: int(cm[m][3, 4] + cm[m][4, 3]) for m in order}

    B = []  # blocks
    H = lambda lvl, t: B.append(("h", lvl, t))
    P = lambda t: B.append(("p", t))
    UL = lambda items: B.append(("ul", items))
    T = lambda hdr, rows, cap, widths=None: B.append(("table", hdr, rows, cap, widths))
    I = lambda f, cap, w=16.0: B.append(("img", f, cap, w))

    # ---------------------------------------------------------------- 2 Abstract
    H(1, "2. Abstract")
    P(f"This report presents a reproducible supervised-classification study for the CSE383 Data Mining course project "
      f"(Track S). The task is to classify short windows of smartphone inertial-sensor data into six activities: WALKING, "
      f"WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING and LAYING. We use the UCI *Human Activity Recognition Using "
      f"Smartphones* dataset ({dims['total_rows']:,} observations, {dims['n_features']} precomputed features) with its official "
      f"subject-disjoint split ({dims['train_rows']:,} training and {dims['test_rows']:,} test windows). A most-frequent-class "
      f"baseline and four taught methods (Decision Tree, K-Nearest Neighbours, Random Forest and an RBF Support Vector Machine) "
      f"were compared under one protocol: standardisation fitted inside a pipeline, hyper-parameters tuned with "
      f"subject-grouped 3-fold cross-validation on the training data only, and a single final evaluation on the held-out test set.")
    P(f"The SVM with RBF kernel was selected by cross-validated macro-F1 ({f4(c.loc[best,'cv_f1_macro'])}) and obtained a held-out test "
      f"accuracy of {f4(c.loc[best,'accuracy'])} and macro-F1 of {f4(c.loc[best,'f1_macro'])}, against {f4(c.loc['Dummy','accuracy'])} "
      f"and {f4(c.loc['Dummy','f1_macro'])} for the baseline. The dominant error is SITTING predicted as STANDING "
      f"({int(cmb[3,4])} of {int(cmb[3].sum())} sitting windows). These results describe how well the selected pipeline recognises activities "
      f"in windows from nine unseen participants; they do not show causation, and no claim is made about predicting future activity.")

    # ---------------------------------------------------------------- 3 Introduction
    H(1, "3. Introduction")
    P("Smartphones contain accelerometers and gyroscopes that record body motion continuously. Recognising what a person is doing "
      "from such signals is a standard supervised data-mining problem: each short segment of sensor data is described by a feature "
      "vector, and a classifier maps the vector to an activity label. The problem is a good fit for the CSE383 chain of task framing, "
      "representation, baseline, taught methods, validation, interpretation and limitations, because it has a clear target, a public "
      "dataset with an official split, and a known difficulty: some activities (for example sitting and standing) are physically similar.")
    P("This project selects Track S of the course brief [11]: a simple baseline and at least two taught methods compared under one "
      "fair protocol, with an imbalance-aware metric and with any threshold or hyper-parameter choice made inside training or "
      "validation evidence. Four taught methods are used. The experiment was run once, frozen, and then documented; this report "
      "describes the frozen run and does not change it.")

    # ---------------------------------------------------------------- 4 Problem definition
    H(1, "4. Problem definition")
    P("**Input.** One observation is a vector of 561 numeric features computed by the dataset authors from one 2.56-second window of "
      "smartphone accelerometer and gyroscope signals. **Output.** One of six activity labels for that window. **Goal.** Learn a function "
      "from training windows and estimate how well it recognises the activity in windows of people it has never seen.")
    P("The system *classifies the activity represented by a sensor window*. It does not predict future activities, does not "
      "segment continuous recordings, and was not evaluated on any device other than the one used by the dataset authors.")

    # ---------------------------------------------------------------- 5 Objectives
    H(1, "5. Project objectives")
    UL([
        "O1. Establish dataset provenance, licence and identity (SHA-256) and validate it before any modelling.",
        "O2. Build leakage-safe preprocessing: every learned transformation is fitted on training data only.",
        "O3. Compare a baseline and four taught classifiers under one split, one pipeline design and one tuning protocol.",
        "O4. Report accuracy plus imbalance-aware multiclass metrics (macro precision, recall and F1, and weighted F1) with per-class detail.",
        "O5. Analyse errors, interpret the results without over-claiming, and state limitations.",
        "O6. Make the exact submitted candidate reproducible from documented setup, seeds, versions and commands.",
    ])

    # ---------------------------------------------------------------- 6 Provenance
    H(1, "6. Dataset provenance and licensing")
    T(["Item", "Value"], [
        ["Dataset", "Human Activity Recognition Using Smartphones (UCI Machine Learning Repository)"],
        ["Source URL", "https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones"],
        ["DOI", "10.24432/C54S4K"],
        ["Creators", "Anguita, Ghio, Oneto, Parra, Reyes-Ortiz (2013) [1]"],
        ["Licence", "Creative Commons Attribution 4.0 International (CC BY 4.0) [10]"],
        ["Retrieval", "Official UCI ZIP downloaded manually by the students and extracted to data/raw/ (not redistributed here)"],
        ["Dimensions", f"{dims['total_rows']:,} observations; {dims['n_features']} features; 6 classes; 30 participants"],
        ["Dataset SHA-256", f"{sha}"],
        ["Hash definition", "SHA-256 over the nine required files, in sorted order, each contributing its relative path and bytes (src/metadata.py). It is not the hash of the ZIP file."],
    ], "Table 1. Dataset identity and provenance (source: outputs/dataset_validation.json).", [4.0, 12.0])
    P("**Attribution.** The data were created by Anguita et al. [1] and are used here under CC BY 4.0. No data were modified; the "
      "dataset files are not included in the submission package. Where this report describes how the data were collected (device, "
      "sampling rate, window length, participants) it relays the dataset authors' own documentation; this project did not "
      "re-derive or verify those details because the raw inertial signals were not used.")
    P("Dataset documentation (as stated by the authors): 30 volunteers performed the activities while carrying a waist-mounted "
      "smartphone; tri-axial acceleration and angular velocity were sampled at 50 Hz and cut into fixed windows of 2.56 s with 50% overlap "
      "(128 readings); roughly 70% of the volunteers form the training set and 30% the test set.")

    # ---------------------------------------------------------------- 7 Unit of analysis
    H(1, "7. Unit of analysis and six-class target definition")
    P("The **unit of analysis is one 2.56-second window**, represented by its 561-feature vector. The **target** is the single activity "
      "label attached to that window by the dataset authors. All 10,299 windows are kept: no observation was excluded, no label was "
      "re-coded and no value was imputed (validation found no missing or infinite values).")
    T(["ID", "Class", "Meaning (window-level activity label)", "Posture/motion type"], [
        ["1", "WALKING", "Walking on level ground", "Dynamic"],
        ["2", "WALKING_UPSTAIRS", "Walking up a staircase", "Dynamic"],
        ["3", "WALKING_DOWNSTAIRS", "Walking down a staircase", "Dynamic"],
        ["4", "SITTING", "Sitting", "Static posture"],
        ["5", "STANDING", "Standing", "Static posture"],
        ["6", "LAYING", "Lying down", "Static posture"],
    ], "Table 2. The six activity classes and the official label mapping (checked against activity_labels.txt by the validator).", [1.2, 4.3, 7.0, 3.5])
    P("**Material validity risk.** Windows overlap by 50% and come from only 30 people, so windows from one participant are highly "
      "dependent. A random split or ordinary k-fold on windows would let near-duplicate windows appear on both sides and would "
      "inflate scores. For this reason the official participant-disjoint split is preserved and the tuning cross-validation is grouped by participant.")

    # ---------------------------------------------------------------- 8 Exploration
    H(1, "8. Dataset exploration and feature description")
    T(["Class", "Train windows", "Test windows", "Train share", "Test share"],
      [[k, f"{tr_c[k]:,}", f"{te_c[k]:,}", f"{100*tr_c[k]/dims['train_rows']:.1f}%", f"{100*te_c[k]/dims['test_rows']:.1f}%"] for k in CLASSES]
      + [["Total", f"{dims['train_rows']:,}", f"{dims['test_rows']:,}", "100%", "100%"]],
      "Table 3. Class distribution in the official split (source: outputs/dataset_validation.json).", [4.6, 3.0, 3.0, 2.7, 2.7])
    I("fig07_class_distribution.png", "Figure 1. Class distribution in the training and test splits (counts of 2.56 s windows).", 13.5)
    P(f"The classes are mildly imbalanced: the training split ranges from {min(tr_c.values()):,} windows (WALKING_DOWNSTAIRS) to "
      f"{max(tr_c.values()):,} (LAYING), a ratio of {max(tr_c.values())/min(tr_c.values()):.2f}. The test split ranges from "
      f"{min(te_c.values())} to {max(te_c.values())} windows. This mild imbalance is why macro-averaged metrics are reported alongside accuracy. "
      f"Training uses {len(tr_s)} participants (IDs {', '.join(map(str, tr_s))}); testing uses {len(te_s)} different participants "
      f"(IDs {', '.join(map(str, te_s))}).")
    P("**Feature description (as documented by the dataset authors).** The 561 features are time-domain and frequency-domain summaries of "
      "the accelerometer and gyroscope signals. Feature names encode the signal (for example tBodyAcc, tGravityAcc, fBodyAccJerk, "
      "tBodyGyro), the statistic (for example mean, std, mad, max, min, energy, entropy, arCoeff, correlation, bandsEnergy) and the "
      "axis (X, Y, Z) or magnitude. The accelerometer signal is separated by the authors into a body-motion component and a gravity component; "
      "gravity-based features therefore describe device orientation. The authors supply the features already normalised to the range [-1, 1].")
    P("**Scope note.** The frozen artifacts do not contain further exploratory statistics (feature distributions, correlations) and the "
      "dataset was not available to the reporting step, so none are reported. Nothing in this section was simulated.")

    # ---------------------------------------------------------------- 9 Validation & preprocessing
    H(1, "9. Data validation and preprocessing")
    P("A validator (src/validation.py) runs before any training. It stops with an exact error message on any failure and never repairs data. "
      "The frozen run passed every check:")
    T(["Check", "Expected", "Result"], [
        ["Required files present", "9 files", "PASS"],
        ["Feature columns", "561 (train and test, and features.txt)", "PASS"],
        ["Rows", f"{dims['train_rows']:,} train / {dims['test_rows']:,} test", "PASS"],
        ["Label mapping and values", "six official classes; activity_labels.txt matches", "PASS"],
        ["Missing / infinite values", "none", "PASS"],
        ["Participants", f"30 in total; {len(tr_s)} train, {len(te_s)} test; no overlap", "PASS"],
        ["Dataset SHA-256 recorded", "64 hex characters", "PASS"],
    ], "Table 4. Validation checks (source: outputs/dataset_validation.json, status PASS).", [5.0, 8.0, 3.0])
    P("**Preprocessing.** The only learned transformation is standardisation (zero mean, unit variance per feature) using scikit-learn's "
      "StandardScaler. It is the first step of every model's Pipeline, so within cross-validation it is re-fitted on each training fold "
      "and applied to the validation fold, and for the final model it is fitted on the full training set and then applied unchanged to the test "
      "set. No feature selection, resampling, imputation or dimensionality reduction was used. Automated tests check that the scaler statistics equal "
      "the training-set statistics and not the combined statistics.")
    P("*Residual leakage caveat:* the dataset authors' own normalisation to [-1, 1] happened before this project, and we cannot audit whether it used "
      "statistics from all participants. It is treated as part of the supplied data.")

    # ---------------------------------------------------------------- 10 Methodology
    H(1, "10. Experimental methodology")
    P("The pipeline is: load and validate -> for each of five models, tune hyper-parameters on the training split with subject-grouped "
      "cross-validation -> refit the best configuration on the full training split -> evaluate once on the official test split -> save metrics, "
      "predictions, confusion matrices, figures and a run manifest. The model for submission is chosen by cross-validated macro-F1 on training data, not by test results.")
    T(["Item", "Value"], [
        ["Frozen run (UTC)", man["timestamp_utc"]],
        ["Code version (git commit)", commit],
        ["Python", f"{pyv} ({plat})"],
        ["Dependencies", ", ".join(f"{k} {v}" for k, v in deps.items())],
        ["Random seed", f"{man['seeds']['global']} (NumPy, Decision Tree, Random Forest, SVM)"],
        ["Run status / tests", "PASS / 17 automated tests passed (FREEZE_RECORD.txt)"],
    ], "Table 5. Frozen experiment record (source: outputs/run_manifest.json, FREEZE_RECORD.txt).", [4.5, 11.5])

    # ---------------------------------------------------------------- 11 Protocol
    H(1, "11. Train/test protocol and participant separation")
    UL([
        f"The official split is used unchanged: {dims['train_rows']:,} training windows from {len(tr_s)} participants and {dims['test_rows']:,} test windows from {len(te_s)} different participants. The validator confirms the two participant sets do not intersect.",
        "All fitting, tuning and model selection use the training split only. The test split is used once, after selection, to report final scores.",
        "Cross-validation inside the training split is GroupKFold with 3 folds, grouped by participant, so a participant's windows never appear in both the training and validation part of a fold. GroupKFold is deterministic (no shuffling).",
        "Every model sees the same split, the same fold assignment, the same scaler design and the same selection metric (macro-F1).",
    ])

    # ---------------------------------------------------------------- 12 Models
    H(1, "12. Baseline and model descriptions")
    T(["Model", "Role", "Idea", "Ref."], [
        ["Dummy (most_frequent)", "Baseline", "Always predicts the most frequent training class (LAYING). Sets the floor that real models must beat.", "[2]"],
        ["DecisionTree", "Taught method", "Recursively splits on one feature threshold at a time to form interpretable rules (CART-style).", "[5]"],
        ["KNN", "Taught method", "Predicts by vote of the k nearest training windows (Euclidean distance on standardised features).", "[6]"],
        ["RandomForest", "Taught method", "Averages many decorrelated decision trees trained on bootstrap samples; reduces variance.", "[4]"],
        ["SVM_RBF", "Taught method", "Maximum-margin classifier with a radial-basis-function kernel, giving smooth non-linear class boundaries.", "[3]"],
    ], "Table 6. Baseline and models (implemented with scikit-learn [2]).", [3.6, 2.6, 8.8, 1.0])
    P("*Syllabus note.* The course brief requires methods inside the approved CSE383 syllabus. The syllabus itself was not available "
      "when this report was prepared, so coverage of these four methods by the course materials is **not independently confirmed** "
      "(see Appendix A and the evidence matrix).")

    # ---------------------------------------------------------------- 13 Tuning and CV
    H(1, "13. Hyperparameter selection and training-only cross-validation")
    T(["Model", "Search grid", "Candidates", "Selected configuration"], [
        ["Dummy", "none", "1", "strategy = most_frequent"],
        ["DecisionTree", "max_depth {5, 10, 20, None} x min_samples_leaf {1, 5}", "8", str(man["models"]["DecisionTree"]["best_params"]).replace("clf__", "")],
        ["KNN", "n_neighbors {3, 5, 9} x weights {uniform, distance}", "6", str(man["models"]["KNN"]["best_params"]).replace("clf__", "")],
        ["RandomForest", "n_estimators {200} x max_depth {None, 20} x min_samples_leaf {1, 2}", "4", str(man["models"]["RandomForest"]["best_params"]).replace("clf__", "")],
        ["SVM_RBF", "C {1, 10} x gamma {scale, 0.001}", "4", str(man["models"]["SVM_RBF"]["best_params"]).replace("clf__", "")],
    ], "Table 7. Hyper-parameter grids (src/train.py) and selected configurations (outputs/run_manifest.json).", [2.7, 6.9, 1.7, 4.7])
    T(["Model", "CV macro-F1 (mean of 3 folds, training data only)"],
      [[m, f4(c.loc[m, "cv_f1_macro"])] for m in order],
      "Table 8. Training-only cross-validation score used for model selection (source: outputs/model_comparison.csv).", [5.0, 11.0])
    I("fig09_cv_versus_test_macro_f1.png", "Figure 2. Training-only cross-validation macro-F1 (means) beside the final held-out test macro-F1.", 13.5)
    cvf, cvs = d["cvf"], d["cvs"]
    # integrity: fold means must reproduce the frozen CV means used for selection
    for m_ in order:
        assert abs(cvf[cvf.model == m_].f1_macro.mean() - c.loc[m_, "cv_f1_macro"]) < 1e-9, m_
    piv = cvf.pivot(index="model", columns="fold", values="f1_macro")
    T(["Model", "Fold 1", "Fold 2", "Fold 3", "Mean", "SD", "Min", "Max"],
      [[m_, *[f4(piv.loc[m_, k]) for k in (1, 2, 3)], f4(cvs.loc[m_, "mean"]), f4(cvs.loc[m_, "std"]), f4(cvs.loc[m_, "min"]), f4(cvs.loc[m_, "max"])] for m_ in order],
      "Table 8a. Per-fold macro-F1 and variability, subject-grouped 3-fold CV on the training data only (sources: submission/tables/cv_fold_scores.csv and cv_fold_summary.csv). SD is the sample standard deviation (ddof = 1) over three folds.",
      [3.0, 1.9, 1.9, 1.9, 1.9, 1.9, 1.8, 1.8])
    nv = cvf[cvf.model == best]
    P("**Variability of the cross-validation evidence.** Selection used the mean of three fold scores. The fold scores in Table 8a were produced with the frozen "
      "parameters and the same GroupKFold assignment, on the training files only (the test files were not opened), and every fold mean reproduces the frozen "
      f"cv_f1_macro value in Table 8. Each fold validates on {int(nv.n_val_subjects.min())} unseen training participants (about {int(nv.n_val_windows.min()):,} to {int(nv.n_val_windows.max()):,} windows). "
      f"{best} has a fold range of {f4(cvs.loc[best,'min'])} to {f4(cvs.loc[best,'max'])} (SD {f4(cvs.loc[best,'std'])}). "
      f"The Random Forest ranges from {f4(cvs.loc['RandomForest','min'])} to {f4(cvs.loc['RandomForest','max'])} (SD {f4(cvs.loc['RandomForest','std'])}), "
      "so the two ranges overlap: the fold-level evidence does not separate the SVM from the Random Forest with confidence. With only three folds the SD is indicative only, "
      "and it is not a confidence interval or a significance test.")
    P("**Search-range note.** Several selected values lie on the edge of their grid (SVM C = 10, KNN k = 9, Random Forest max_depth = 20 and "
      "min_samples_leaf = 1, Decision Tree min_samples_leaf = 5). The grids were deliberately small, so better settings may exist outside them; "
      "all models received a search of comparable, modest size (4 to 8 candidates), but the budgets are not identical.")

    # ---------------------------------------------------------------- 14 Metrics
    H(1, "14. Evaluation metrics")
    P("For class k, let TP, FP and FN be true positives, false positives and false negatives. **Precision** = TP/(TP+FP); **Recall** = TP/(TP+FN); "
      "**F1** = 2 x Precision x Recall / (Precision + Recall). **Accuracy** is the share of correctly classified windows. **Macro** averages "
      "give every class the same weight regardless of its size; **weighted F1** weights each class's F1 by its test support. The "
      "**confusion matrix** counts windows by true class (rows) and predicted class (columns).")
    P("**Why macro metrics for six classes.** Accuracy can hide poor performance on small classes and rewards majority-class guessing: the baseline reaches "
      f"{f4(c.loc['Dummy','accuracy'])} accuracy by predicting only LAYING, yet its macro-F1 is {f4(c.loc['Dummy','f1_macro'])}. Macro precision shows how "
      "trustworthy predictions of each class are on average, macro recall shows how many true windows of each class are found, and macro-F1 combines both, "
      "so a model must do well on every activity, including rarer ones such as WALKING_DOWNSTAIRS, to score well. Weighted F1 is reported to show the effect of class size.")

    # ---------------------------------------------------------------- 15 Results
    H(1, "15. Experimental results")
    T(["Evidence type", "Source in this project", "Used for", "Status"], [
        ["Training-only cross-validation", "outputs/model_comparison.csv (cv_f1_macro)", "Model selection (Section 13)", "Measured; mean only"],
        ["Final held-out test scores", "outputs/test_metrics.json, predictions.csv", "Final comparison (Sections 15 to 18)", "Measured; single evaluation"],
        ["External published research", "None quoted", "Context only (Sections 3 and 6)", "No external benchmark figures are reproduced or claimed"],
    ], "Table 9. The three kinds of evidence and how this report keeps them separate.", [3.8, 5.2, 4.2, 2.8])
    T(["Model", "Accuracy", "Macro precision", "Macro recall", "Macro F1", "Weighted F1"],
      [[m, f4(c.loc[m, "accuracy"]), f4(c.loc[m, "precision_macro"]), f4(c.loc[m, "recall_macro"]), f4(c.loc[m, "f1_macro"]), f4(c.loc[m, "f1_weighted"])] for m in order],
      f"Table 10. Final held-out test results, n = {n_test:,} windows from {len(te_s)} unseen participants (source: outputs/test_metrics.json).", [3.4, 2.4, 2.8, 2.5, 2.4, 2.5])
    T(["Class", "Precision", "Recall", "F1", "Support"],
      [[k, f4(svm[k]["precision"]), f4(svm[k]["recall"]), f4(svm[k]["f1-score"]), str(int(svm[k]["support"]))] for k in CLASSES]
      + [["macro avg", f4(svm["macro avg"]["precision"]), f4(svm["macro avg"]["recall"]), f4(svm["macro avg"]["f1-score"]), str(int(svm["macro avg"]["support"]))],
         ["weighted avg", f4(svm["weighted avg"]["precision"]), f4(svm["weighted avg"]["recall"]), f4(svm["weighted avg"]["f1-score"]), str(int(svm["weighted avg"]["support"]))]],
      f"Table 11. Per-class test metrics of the selected model {best} (source: outputs/classification_reports.json).", [4.6, 2.8, 2.8, 2.8, 3.0])
    I("fig05_per_class_precision_recall_f1_best_model.png", f"Figure 3. Precision, recall and F1 per activity for {best}.", 14.5)
    P(f"**Sanity check of the baseline.** The Dummy model predicts LAYING for every window, so its accuracy equals the LAYING share of the test set "
      f"({te_c['LAYING']}/{n_test} = {te_c['LAYING']/n_test:.4f}) and its macro recall is 1/6; both match the artifacts.")

    # ---------------------------------------------------------------- 16 Comparison
    H(1, "16. Model comparison")
    gaps = [(order[i], order[i + 1], c.loc[order[i], "accuracy"] - c.loc[order[i + 1], "accuracy"], c.loc[order[i], "f1_macro"] - c.loc[order[i + 1], "f1_macro"]) for i in range(len(order) - 1)]
    T(["Better model", "Next model", "Accuracy difference", "Macro-F1 difference"],
      [[a, b, f"{g:+.4f}", f"{h:+.4f}"] for a, b, g, h in gaps],
      "Table 12. Differences between neighbouring models in the test-score ranking (derived from Table 10).", [3.8, 3.8, 4.2, 4.2])
    I("fig03_accuracy_comparison.png", "Figure 4. Test accuracy of the five models.", 11.5)
    I("fig04_macro_f1_comparison.png", "Figure 5. Test macro-F1 of the five models.", 11.5)
    I("fig06_per_class_f1_by_model.png", "Figure 6. Per-class test F1 of every model.", 14.0)
    P(f"The ranking is the same under accuracy, macro-F1 and the training-only cross-validation score: {', '.join(order)}. All four real models are far above the baseline. "
      f"{best} leads the next model by {gap_svm_rf:.4f} accuracy. The comparison is fair in the sense required by the course brief: identical split, identical folds, "
      "identical scaler, identical selection metric, fixed seed. It is **not** a statistical-significance claim: only one train/test split and nine test participants "
      "are available, and no significance test was run.")
    T(["Subject"] + ["Windows"] + [m for m in order if m != "Dummy"], ps_rows,
      f"Table 13. Post-hoc descriptive test accuracy per held-out participant, computed from the frozen predictions file (no model was re-run; not used for selection).",
      None)
    P(f"Per-participant test accuracy of {best} ranges from {ps_svm.min():.3f} to {ps_svm.max():.3f} (mean {ps_svm.mean():.3f}), which shows that a single overall number "
      "hides between-participant differences and that the overall score depends on which people are in the test set.")

    # ---------------------------------------------------------------- 17 Confusion matrix
    H(1, "17. Confusion matrix analysis")
    I("fig01_confusion_matrix_best_model.png", f"Figure 7. Six-class confusion matrix of {best} on the test set (counts and row percentages).", 13.0)
    P(f"Rows are true activities and columns are predicted activities; every row sums to the class support. For {best}: LAYING is recognised perfectly "
      f"({int(cmb[5,5])}/{int(cmb[5].sum())}); the three walking classes are recognised with recall {svm['WALKING']['recall']:.3f}, {svm['WALKING_UPSTAIRS']['recall']:.3f} "
      f"and {svm['WALKING_DOWNSTAIRS']['recall']:.3f}; the static postures SITTING and STANDING have recall {svm['SITTING']['recall']:.3f} and {svm['STANDING']['recall']:.3f}. "
      "Errors concentrate in two blocks: the static-posture pair (SITTING/STANDING) and the dynamic walking trio. There are almost no errors between a static and a dynamic class.")
    I("fig02_confusion_matrices_all_models.png", "Figure 8. Confusion matrices of all five models (same colour scale: share of the true class).", 16.0)
    T(["True class (rows) / Predicted (columns)"] + CLASSES,
      [[CLASSES[i]] + [str(int(v)) for v in cmb[i]] for i in range(6)],
      f"Table 14. Confusion matrix of {best} (source: outputs/confusion_matrices.json).", [4.2, 1.6, 2.3, 2.5, 1.7, 1.8, 1.7])

    # ---------------------------------------------------------------- 18 Error analysis
    H(1, "18. Error analysis")
    e = d["err"].head(8)
    T(["True activity", "Predicted as", "Count", "% of true class"],
      [[r.true_activity, r.predicted_as, str(int(r["count"])), f"{r.pct_of_true_class:.2f}"] for _, r in e.iterrows()],
      f"Table 15. Most frequent errors of {best} (source: reports/tables/error_analysis_best_model.csv).", [5.0, 5.0, 2.5, 3.5])
    I("fig08_most_frequent_errors_best_model.png", f"Figure 9. The ten most frequent classification errors of {best}.", 14.0)
    total_err = int(cmb.sum() - np.trace(cmb))
    P(f"{best} misclassifies {total_err} of {n_test:,} test windows. The single largest confusion, SITTING predicted as STANDING "
      f"({int(cmb[3,4])} windows, {100*cmb[3,4]/cmb[3].sum():.1f}% of sitting), accounts for {100*cmb[3,4]/total_err:.1f}% of all its errors; the reverse "
      f"direction adds {int(cmb[4,3])}. Together, SITTING/STANDING confusions account for {100*(cmb[3,4]+cmb[4,3])/total_err:.1f}% of its errors. "
      f"The second group is WALKING_DOWNSTAIRS predicted as WALKING_UPSTAIRS ({int(cmb[2,1])}) and WALKING_UPSTAIRS predicted as WALKING ({int(cmb[1,0])}).")
    T(["Model", "SITTING<->STANDING errors", "Share of its test errors"],
      [[m, str(sit_stand[m]), f"{100*sit_stand[m]/(cm[m].sum()-np.trace(cm[m])):.1f}%" if m != "Dummy" else "n/a (predicts one class)"] for m in order],
      "Table 16. SITTING/STANDING confusions per model (derived from outputs/confusion_matrices.json).", [4.0, 5.5, 6.5])

    # ---------------------------------------------------------------- 19 Interpretation
    H(1, "19. Interpretation and discussion")
    P(f"**What the evidence supports.** Under this protocol the RBF-SVM recognises activities in windows from unseen participants better than the Random Forest, KNN and "
      f"Decision Tree, and all of them beat the baseline by a wide margin. The ordering is consistent across accuracy, macro-F1 and cross-validation.")
    P("**Why the SVM may have performed best (plausible, not tested).** After standardisation the 561 features are correlated and the class boundaries are probably "
      "smooth and non-linear; a margin-based RBF kernel can model such boundaries with a few well-regularised parameters. A single decision tree uses axis-aligned thresholds and "
      "overfits, a forest reduces that variance but still splits one feature at a time, and KNN weights all 561 standardised features equally in Euclidean distance, "
      "which can dilute informative features. No ablation was run, so these remain hypotheses.")
    P(f"**Why SITTING and STANDING are confused.** Both are static postures with almost no body motion, so the motion-related features carry little information. "
      "With a waist-mounted phone the main difference is the slight change in torso orientation relative to gravity, which is small and varies between people "
      "and how the phone sits. LAYING, in contrast, changes the gravity direction strongly, which matches its near-perfect recognition. As exploratory support, the "
      "largest Random Forest importances (Figure 10) are gravity-orientation features such as tGravityAcc means, minima and angles to the gravity vector. Impurity importance "
      "is descriptive and model-specific; it does not show that these features cause the activity or explain the SVM.")
    I("fig10_randomforest_feature_importance_exploratory.png", "Figure 10. Exploratory RandomForest impurity importances (top 20). Not causal and not an explanation of the selected SVM.", 13.5)
    P("**Cross-validation versus test.** Every model scored lower in training-only cross-validation than on the test set (Figure 2), for example "
      f"{best}: {f4(c.loc[best,'cv_f1_macro'])} versus {f4(c.loc[best,'f1_macro'])}. Possible reasons, none of which were tested, are that each CV fold trains on only about two thirds of "
      "the 21 training participants, so the final model has more data and more diverse people, and that the nine test participants may happen to be easier. The size of "
      "the gap should not be read as evidence about real-world performance.")
    P("**What the evidence does not prove.** It does not prove the SVM is significantly better than the Random Forest, does not show performance for new devices, body positions, "
      "sampling conditions or populations, does not establish why any feature matters, and does not show future-activity prediction.")

    # ---------------------------------------------------------------- 20 Limitations
    H(1, "20. Limitations and threats to validity")
    UL([
        "**Few participants.** Only 30 people, nine in the test set; per-participant accuracy varies (Table 13), windows are correlated, and no confidence interval or significance test was computed.",
        "**One split, one seed.** The official split gives a single estimate; repeated participant-level resampling was not performed.",
        "**Cross-validation variability is only indicative.** Fold-level scores are reported (Table 8a), but only 3 folds are used, each fold has 7 participants, and no confidence interval or significance test was computed.",
        "**Small, edge-touching grids.** Several selected values sit on grid edges; better configurations may exist. Search budgets differ slightly (4 to 8 candidates).",
        "**Precomputed features.** Features were engineered and normalised by the dataset authors; the project cannot audit that step and did not use raw signals.",
        "**Single device and placement.** All data come from one waist-mounted phone model; transfer to other phones, positions or people is untested.",
        "**Controlled labels.** Activities were performed in a protocol; real-life activity is less cleanly separated, and window-level classification ignores context over time.",
        "**Syllabus coverage unconfirmed.** The supplied course brief requires approved-syllabus methods, but the syllabus was not available; instructor confirmation is outstanding.",
        "**LO3 not demonstrated.** The brief lists an unsupervised learning outcome (LO3); this supervised project does not provide that evidence (Appendix A).",
        "**Software environment.** Results were produced with the pinned versions in Table 5; other versions may change numbers slightly.",
    ])

    # ---------------------------------------------------------------- 21 Conclusion
    H(1, "21. Conclusion and future work")
    P(f"A leakage-safe, reproducible pipeline compared a baseline and four taught classifiers on the official UCI HAR split. The cross-validation-selected {best} reached "
      f"test accuracy {f4(c.loc[best,'accuracy'])} and macro-F1 {f4(c.loc[best,'f1_macro'])} (baseline: {f4(c.loc['Dummy','accuracy'])} and {f4(c.loc['Dummy','f1_macro'])}). Most remaining errors "
      "separate SITTING from STANDING and the three walking variants from each other. The evidence supports the stated ranking for this dataset and protocol; it does not support "
      "claims of statistical significance, causal explanation, generalisation to other settings or future-activity prediction.")
    P("**Future work (not done here):** extend the fold-level CV spread with more folds or repeated participant-level resampling; widen the hyper-parameter grids; add a "
      "paired test across participants; study the static-posture confusion with additional orientation features; and, if approved, add the supplementary clustering analysis "
      "described in Appendix A.")

    # ---------------------------------------------------------------- 22 References
    H(1, "22. References")
    UL([
        "[1] Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). A Public Domain Dataset for Human Activity Recognition Using Smartphones. 21st European Symposium on Artificial Neural Networks (ESANN 2013). UCI Machine Learning Repository, DOI 10.24432/C54S4K. https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones",
        "[2] Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825-2830.",
        "[3] Cortes, C., & Vapnik, V. (1995). Support-vector networks. Machine Learning, 20(3), 273-297.",
        "[4] Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32.",
        "[5] Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984). Classification and Regression Trees. Wadsworth.",
        "[6] Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. IEEE Transactions on Information Theory, 13(1), 21-27.",
        "[7] Harris, C. R. et al. (2020). Array programming with NumPy. Nature, 585, 357-362.",
        "[8] McKinney, W. (2010). Data structures for statistical computing in Python. Proceedings of the 9th Python in Science Conference, 56-61.",
        "[9] Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. Computing in Science & Engineering, 9(3), 90-95.",
        "[10] Creative Commons. Attribution 4.0 International (CC BY 4.0). https://creativecommons.org/licenses/by/4.0/",
        "[11] MSA University, CSE Department. CSE383 Data Mining, Course Project brief, Fall 2026 / S91 (Course_Project.pdf).",
    ])

    # ---------------------------------------------------------------- Appendices
    H(1, "Appendix A. Learning-outcome mapping and syllabus compliance")
    T(["Outcome (course brief)", "Evidence in this project", "Status"], [
        ["LO1 (A4): contemporary technologies for preprocessing and analysis; justify representation and preprocessing choices",
         "Sections 7 to 9 (unit of analysis, validation, leakage-safe StandardScaler in a Pipeline, use of authors' features); evidence matrix rows E04 to E07", "Addressed"],
        ["LO2 (B4): evaluate performance and suitability of classification models for a specific application",
         "Sections 12 to 19 (baseline, four methods, fair protocol, macro metrics, confusion and error analysis)", "Addressed"],
        ["LO3 (B4): measure performance of unsupervised data-mining models for a specific application",
         "This is a supervised (Track S) project and contains no unsupervised model. It does NOT demonstrate LO3.", "Not demonstrated"],
        ["LO4 (C4): solve a field problem with appropriate methods in a computer-based application",
         "Whole project: activity recognition solved with a reproducible Python application (repository, run.bat)", "Addressed"],
    ], "Table A1. Mapping to the learning outcomes listed in the course brief [11].", [6.0, 8.0, 2.0])
    P("**Syllabus compliance.** The brief says to use only methods inside the approved CSE383 syllabus unless a bounded extension is approved. The "
      "supplied materials contain the project brief only, not the syllabus or lecture list, so it is **not confirmed** that Decision Tree, KNN, Random Forest and SVM "
      "(RBF) are all covered; no approval is claimed. The brief does name K-means as the Track U method, which indicates K-means is part of the course, but whether an unsupervised "
      "supplement is accepted inside a Track S submission is for the instructor to decide.")
    P("**Optional LO3 supplement (proposal only; not implemented, no results exist).** If the instructor confirms it is relevant and approved, add a separate "
      "clustering analysis that never alters the supervised results: standardise the training features inside a fitted pipeline; run K-means for several plausible K "
      "(for example 2 to 10) with fixed seeds; compare K by internal validation (inertia/elbow and silhouette) and cluster sizes; check stability across seeds or participant-grouped "
      "subsamples; use the true labels only diagnostically (for example adjusted Rand index) and never for fitting.")

    H(1, "Appendix B. Reproducibility summary")
    P("**Public repository:** https://github.com/theEvile/CSE383-Human-Activity-Recognition (branch main). It holds the code, tests, frozen outputs, report sources and this submission package, and excludes the raw dataset. The frozen run was produced from local commit " + commit[:12] + "; the public repository starts from a single upload commit of the same files, so that hash does not appear in its history.")
    P("Full instructions are in submission/REPRODUCIBILITY.md. In short, from the project folder on Windows: extract the official UCI archive into data/raw/, run setup.bat, then run.bat. "
      f"The frozen candidate is git commit {commit[:12]} with dataset SHA-256 {sha[:16]}...; outputs are in outputs/, models/ and reports/.")
    return B
