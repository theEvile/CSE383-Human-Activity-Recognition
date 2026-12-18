# Human Activity Recognition Using Smartphone Sensors
### Track S: Supervised Six-Class Classification on the UCI HAR Dataset

**CSE Department - Faculty of Engineering - MSA | Fall 2026 / S91 | CSE383 - Data Mining | Course Project**  
Course Instructor: Dr. Ahmed Ayoub | TA: Eng. Dina Magdy

| Name | ID |
|---|---|
| Mohamed Wessam | 246423 |
| Ramez Rafaat | 247585 |

**Date:** 18 December 2026  |  **Grade:** (instructor use)

Frozen candidate: git commit `0fedc8a0c6054a47045598bafc4c8e8de0b2e7dd`; dataset SHA-256 `ed17e2629b33d7342034c5155390d248fab9a679dac220c37048ac6dc11a4c9b`; status PASS; 17 automated tests passed.

*Section 1 of the required structure is this title block. Section numbers below follow the required report structure.*

## 2. Abstract

This report presents a reproducible supervised-classification study for the CSE383 Data Mining course project (Track S). The task is to classify short windows of smartphone inertial-sensor data into six activities: WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING and LAYING. We use the UCI *Human Activity Recognition Using Smartphones* dataset (10,299 observations, 561 precomputed features) with its official subject-disjoint split (7,352 training and 2,947 test windows). A most-frequent-class baseline and four taught methods (Decision Tree, K-Nearest Neighbours, Random Forest and an RBF Support Vector Machine) were compared under one protocol: standardisation fitted inside a pipeline, hyper-parameters tuned with subject-grouped 3-fold cross-validation on the training data only, and a single final evaluation on the held-out test set.

The SVM with RBF kernel was selected by cross-validated macro-F1 (0.9042) and obtained a held-out test accuracy of 0.9552 and macro-F1 of 0.9546, against 0.1822 and 0.0514 for the baseline. The dominant error is SITTING predicted as STANDING (54 of 491 sitting windows). These results describe how well the selected pipeline recognises activities in windows from nine unseen participants; they do not show causation, and no claim is made about predicting future activity.

## 3. Introduction

Smartphones contain accelerometers and gyroscopes that record body motion continuously. Recognising what a person is doing from such signals is a standard supervised data-mining problem: each short segment of sensor data is described by a feature vector, and a classifier maps the vector to an activity label. The problem is a good fit for the CSE383 chain of task framing, representation, baseline, taught methods, validation, interpretation and limitations, because it has a clear target, a public dataset with an official split, and a known difficulty: some activities (for example sitting and standing) are physically similar.

This project selects Track S of the course brief [11]: a simple baseline and at least two taught methods compared under one fair protocol, with an imbalance-aware metric and with any threshold or hyper-parameter choice made inside training or validation evidence. Four taught methods are used. The experiment was run once, frozen, and then documented; this report describes the frozen run and does not change it.

## 4. Problem definition

**Input.** One observation is a vector of 561 numeric features computed by the dataset authors from one 2.56-second window of smartphone accelerometer and gyroscope signals. **Output.** One of six activity labels for that window. **Goal.** Learn a function from training windows and estimate how well it recognises the activity in windows of people it has never seen.

The system *classifies the activity represented by a sensor window*. It does not predict future activities, does not segment continuous recordings, and was not evaluated on any device other than the one used by the dataset authors.

## 5. Project objectives

- O1. Establish dataset provenance, licence and identity (SHA-256) and validate it before any modelling.
- O2. Build leakage-safe preprocessing: every learned transformation is fitted on training data only.
- O3. Compare a baseline and four taught classifiers under one split, one pipeline design and one tuning protocol.
- O4. Report accuracy plus imbalance-aware multiclass metrics (macro precision, recall and F1, and weighted F1) with per-class detail.
- O5. Analyse errors, interpret the results without over-claiming, and state limitations.
- O6. Make the exact submitted candidate reproducible from documented setup, seeds, versions and commands.

## 6. Dataset provenance and licensing

**Table 1. Dataset identity and provenance (source: outputs/dataset_validation.json).**

| Item | Value |
|---|---|
| Dataset | Human Activity Recognition Using Smartphones (UCI Machine Learning Repository) |
| Source URL | https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones |
| DOI | 10.24432/C54S4K |
| Creators | Anguita, Ghio, Oneto, Parra, Reyes-Ortiz (2013) [1] |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0) [10] |
| Retrieval | Official UCI ZIP downloaded manually by the students and extracted to data/raw/ (not redistributed here) |
| Dimensions | 10,299 observations; 561 features; 6 classes; 30 participants |
| Dataset SHA-256 | ed17e2629b33d7342034c5155390d248fab9a679dac220c37048ac6dc11a4c9b |
| Hash definition | SHA-256 over the nine required files, in sorted order, each contributing its relative path and bytes (src/metadata.py). It is not the hash of the ZIP file. |

**Attribution.** The data were created by Anguita et al. [1] and are used here under CC BY 4.0. No data were modified; the dataset files are not included in the submission package. Where this report describes how the data were collected (device, sampling rate, window length, participants) it relays the dataset authors' own documentation; this project did not re-derive or verify those details because the raw inertial signals were not used.

Dataset documentation (as stated by the authors): 30 volunteers performed the activities while carrying a waist-mounted smartphone; tri-axial acceleration and angular velocity were sampled at 50 Hz and cut into fixed windows of 2.56 s with 50% overlap (128 readings); roughly 70% of the volunteers form the training set and 30% the test set.

## 7. Unit of analysis and six-class target definition

The **unit of analysis is one 2.56-second window**, represented by its 561-feature vector. The **target** is the single activity label attached to that window by the dataset authors. All 10,299 windows are kept: no observation was excluded, no label was re-coded and no value was imputed (validation found no missing or infinite values).

**Table 2. The six activity classes and the official label mapping (checked against activity_labels.txt by the validator).**

| ID | Class | Meaning (window-level activity label) | Posture/motion type |
|---|---|---|---|
| 1 | WALKING | Walking on level ground | Dynamic |
| 2 | WALKING_UPSTAIRS | Walking up a staircase | Dynamic |
| 3 | WALKING_DOWNSTAIRS | Walking down a staircase | Dynamic |
| 4 | SITTING | Sitting | Static posture |
| 5 | STANDING | Standing | Static posture |
| 6 | LAYING | Lying down | Static posture |

**Material validity risk.** Windows overlap by 50% and come from only 30 people, so windows from one participant are highly dependent. A random split or ordinary k-fold on windows would let near-duplicate windows appear on both sides and would inflate scores. For this reason the official participant-disjoint split is preserved and the tuning cross-validation is grouped by participant.

## 8. Dataset exploration and feature description

**Table 3. Class distribution in the official split (source: outputs/dataset_validation.json).**

| Class | Train windows | Test windows | Train share | Test share |
|---|---|---|---|---|
| WALKING | 1,226 | 496 | 16.7% | 16.8% |
| WALKING_UPSTAIRS | 1,073 | 471 | 14.6% | 16.0% |
| WALKING_DOWNSTAIRS | 986 | 420 | 13.4% | 14.3% |
| SITTING | 1,286 | 491 | 17.5% | 16.7% |
| STANDING | 1,374 | 532 | 18.7% | 18.1% |
| LAYING | 1,407 | 537 | 19.1% | 18.2% |
| Total | 7,352 | 2,947 | 100% | 100% |

![Figure 1. Class distribution in the training and test splits (counts of 2.56 s windows).](figures/fig07_class_distribution.png)

*Figure 1. Class distribution in the training and test splits (counts of 2.56 s windows).*

The classes are mildly imbalanced: the training split ranges from 986 windows (WALKING_DOWNSTAIRS) to 1,407 (LAYING), a ratio of 1.43. The test split ranges from 420 to 537 windows. This mild imbalance is why macro-averaged metrics are reported alongside accuracy. Training uses 21 participants (IDs 1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30); testing uses 9 different participants (IDs 2, 4, 9, 10, 12, 13, 18, 20, 24).

**Feature description (as documented by the dataset authors).** The 561 features are time-domain and frequency-domain summaries of the accelerometer and gyroscope signals. Feature names encode the signal (for example tBodyAcc, tGravityAcc, fBodyAccJerk, tBodyGyro), the statistic (for example mean, std, mad, max, min, energy, entropy, arCoeff, correlation, bandsEnergy) and the axis (X, Y, Z) or magnitude. The accelerometer signal is separated by the authors into a body-motion component and a gravity component; gravity-based features therefore describe device orientation. The authors supply the features already normalised to the range [-1, 1].

**Scope note.** The frozen artifacts do not contain further exploratory statistics (feature distributions, correlations) and the dataset was not available to the reporting step, so none are reported. Nothing in this section was simulated.

## 9. Data validation and preprocessing

A validator (src/validation.py) runs before any training. It stops with an exact error message on any failure and never repairs data. The frozen run passed every check:

**Table 4. Validation checks (source: outputs/dataset_validation.json, status PASS).**

| Check | Expected | Result |
|---|---|---|
| Required files present | 9 files | PASS |
| Feature columns | 561 (train and test, and features.txt) | PASS |
| Rows | 7,352 train / 2,947 test | PASS |
| Label mapping and values | six official classes; activity_labels.txt matches | PASS |
| Missing / infinite values | none | PASS |
| Participants | 30 in total; 21 train, 9 test; no overlap | PASS |
| Dataset SHA-256 recorded | 64 hex characters | PASS |

**Preprocessing.** The only learned transformation is standardisation (zero mean, unit variance per feature) using scikit-learn's StandardScaler. It is the first step of every model's Pipeline, so within cross-validation it is re-fitted on each training fold and applied to the validation fold, and for the final model it is fitted on the full training set and then applied unchanged to the test set. No feature selection, resampling, imputation or dimensionality reduction was used. Automated tests check that the scaler statistics equal the training-set statistics and not the combined statistics.

*Residual leakage caveat:* the dataset authors' own normalisation to [-1, 1] happened before this project, and we cannot audit whether it used statistics from all participants. It is treated as part of the supplied data.

## 10. Experimental methodology

The pipeline is: load and validate -> for each of five models, tune hyper-parameters on the training split with subject-grouped cross-validation -> refit the best configuration on the full training split -> evaluate once on the official test split -> save metrics, predictions, confusion matrices, figures and a run manifest. The model for submission is chosen by cross-validated macro-F1 on training data, not by test results.

**Table 5. Frozen experiment record (source: outputs/run_manifest.json, FREEZE_RECORD.txt).**

| Item | Value |
|---|---|
| Frozen run (UTC) | 2026-12-13T00:42:40+00:00 |
| Code version (git commit) | 0fedc8a0c6054a47045598bafc4c8e8de0b2e7dd |
| Python | 3.11.9 (Windows-10-10.0.19045-SP0) |
| Dependencies | numpy 2.4.6, pandas 3.0.5, scikit-learn 1.9.1, matplotlib 3.11.2, joblib 1.6.0, pytest 9.1.1 |
| Random seed | 42 (NumPy, Decision Tree, Random Forest, SVM) |
| Run status / tests | PASS / 17 automated tests passed (FREEZE_RECORD.txt) |

## 11. Train/test protocol and participant separation

- The official split is used unchanged: 7,352 training windows from 21 participants and 2,947 test windows from 9 different participants. The validator confirms the two participant sets do not intersect.
- All fitting, tuning and model selection use the training split only. The test split is used once, after selection, to report final scores.
- Cross-validation inside the training split is GroupKFold with 3 folds, grouped by participant, so a participant's windows never appear in both the training and validation part of a fold. GroupKFold is deterministic (no shuffling).
- Every model sees the same split, the same fold assignment, the same scaler design and the same selection metric (macro-F1).

## 12. Baseline and model descriptions

**Table 6. Baseline and models (implemented with scikit-learn [2]).**

| Model | Role | Idea | Ref. |
|---|---|---|---|
| Dummy (most_frequent) | Baseline | Always predicts the most frequent training class (LAYING). Sets the floor that real models must beat. | [2] |
| DecisionTree | Taught method | Recursively splits on one feature threshold at a time to form interpretable rules (CART-style). | [5] |
| KNN | Taught method | Predicts by vote of the k nearest training windows (Euclidean distance on standardised features). | [6] |
| RandomForest | Taught method | Averages many decorrelated decision trees trained on bootstrap samples; reduces variance. | [4] |
| SVM_RBF | Taught method | Maximum-margin classifier with a radial-basis-function kernel, giving smooth non-linear class boundaries. | [3] |

*Syllabus note.* The course brief requires methods inside the approved CSE383 syllabus. The syllabus itself was not available when this report was prepared, so coverage of these four methods by the course materials is **not independently confirmed** (see Appendix A and the evidence matrix).

## 13. Hyperparameter selection and training-only cross-validation

**Table 7. Hyper-parameter grids (src/train.py) and selected configurations (outputs/run_manifest.json).**

| Model | Search grid | Candidates | Selected configuration |
|---|---|---|---|
| Dummy | none | 1 | strategy = most_frequent |
| DecisionTree | max_depth {5, 10, 20, None} x min_samples_leaf {1, 5} | 8 | {'max_depth': 10, 'min_samples_leaf': 5} |
| KNN | n_neighbors {3, 5, 9} x weights {uniform, distance} | 6 | {'n_neighbors': 9, 'weights': 'distance'} |
| RandomForest | n_estimators {200} x max_depth {None, 20} x min_samples_leaf {1, 2} | 4 | {'max_depth': 20, 'min_samples_leaf': 1, 'n_estimators': 200} |
| SVM_RBF | C {1, 10} x gamma {scale, 0.001} | 4 | {'C': 10, 'gamma': 0.001} |

**Table 8. Training-only cross-validation score used for model selection (source: outputs/model_comparison.csv).**

| Model | CV macro-F1 (mean of 3 folds, training data only) |
|---|---|
| SVM_RBF | 0.9042 |
| RandomForest | 0.8822 |
| KNN | 0.8554 |
| DecisionTree | 0.8261 |
| Dummy | 0.0535 |

![Figure 2. Training-only cross-validation macro-F1 (means) beside the final held-out test macro-F1.](figures/fig09_cv_versus_test_macro_f1.png)

*Figure 2. Training-only cross-validation macro-F1 (means) beside the final held-out test macro-F1.*

**Table 8a. Per-fold macro-F1 and variability, subject-grouped 3-fold CV on the training data only (sources: submission/tables/cv_fold_scores.csv and cv_fold_summary.csv). SD is the sample standard deviation (ddof = 1) over three folds.**

| Model | Fold 1 | Fold 2 | Fold 3 | Mean | SD | Min | Max |
|---|---|---|---|---|---|---|---|
| SVM_RBF | 0.9362 | 0.8916 | 0.8849 | 0.9042 | 0.0279 | 0.8849 | 0.9362 |
| RandomForest | 0.9196 | 0.8521 | 0.8748 | 0.8822 | 0.0343 | 0.8521 | 0.9196 |
| KNN | 0.8710 | 0.8561 | 0.8390 | 0.8554 | 0.0160 | 0.8390 | 0.8710 |
| DecisionTree | 0.8324 | 0.8020 | 0.8439 | 0.8261 | 0.0216 | 0.8020 | 0.8439 |
| Dummy | 0.0511 | 0.0548 | 0.0547 | 0.0535 | 0.0021 | 0.0511 | 0.0548 |

**Variability of the cross-validation evidence.** Selection used the mean of three fold scores. The fold scores in Table 8a were produced with the frozen parameters and the same GroupKFold assignment, on the training files only (the test files were not opened), and every fold mean reproduces the frozen cv_f1_macro value in Table 8. Each fold validates on 7 unseen training participants (about 2,438 to 2,459 windows). SVM_RBF has a fold range of 0.8849 to 0.9362 (SD 0.0279). The Random Forest ranges from 0.8521 to 0.9196 (SD 0.0343), so the two ranges overlap: the fold-level evidence does not separate the SVM from the Random Forest with confidence. With only three folds the SD is indicative only, and it is not a confidence interval or a significance test.

**Search-range note.** Several selected values lie on the edge of their grid (SVM C = 10, KNN k = 9, Random Forest max_depth = 20 and min_samples_leaf = 1, Decision Tree min_samples_leaf = 5). The grids were deliberately small, so better settings may exist outside them; all models received a search of comparable, modest size (4 to 8 candidates), but the budgets are not identical.

## 14. Evaluation metrics

For class k, let TP, FP and FN be true positives, false positives and false negatives. **Precision** = TP/(TP+FP); **Recall** = TP/(TP+FN); **F1** = 2 x Precision x Recall / (Precision + Recall). **Accuracy** is the share of correctly classified windows. **Macro** averages give every class the same weight regardless of its size; **weighted F1** weights each class's F1 by its test support. The **confusion matrix** counts windows by true class (rows) and predicted class (columns).

**Why macro metrics for six classes.** Accuracy can hide poor performance on small classes and rewards majority-class guessing: the baseline reaches 0.1822 accuracy by predicting only LAYING, yet its macro-F1 is 0.0514. Macro precision shows how trustworthy predictions of each class are on average, macro recall shows how many true windows of each class are found, and macro-F1 combines both, so a model must do well on every activity, including rarer ones such as WALKING_DOWNSTAIRS, to score well. Weighted F1 is reported to show the effect of class size.

## 15. Experimental results

**Table 9. The three kinds of evidence and how this report keeps them separate.**

| Evidence type | Source in this project | Used for | Status |
|---|---|---|---|
| Training-only cross-validation | outputs/model_comparison.csv (cv_f1_macro) | Model selection (Section 13) | Measured; mean only |
| Final held-out test scores | outputs/test_metrics.json, predictions.csv | Final comparison (Sections 15 to 18) | Measured; single evaluation |
| External published research | None quoted | Context only (Sections 3 and 6) | No external benchmark figures are reproduced or claimed |

**Table 10. Final held-out test results, n = 2,947 windows from 9 unseen participants (source: outputs/test_metrics.json).**

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |
|---|---|---|---|---|---|
| SVM_RBF | 0.9552 | 0.9569 | 0.9536 | 0.9546 | 0.9551 |
| RandomForest | 0.9270 | 0.9279 | 0.9240 | 0.9252 | 0.9269 |
| KNN | 0.8907 | 0.8997 | 0.8857 | 0.8878 | 0.8899 |
| DecisionTree | 0.8714 | 0.8716 | 0.8683 | 0.8690 | 0.8709 |
| Dummy | 0.1822 | 0.0304 | 0.1667 | 0.0514 | 0.0562 |

**Table 11. Per-class test metrics of the selected model SVM_RBF (source: outputs/classification_reports.json).**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| WALKING | 0.9586 | 0.9798 | 0.9691 | 496 |
| WALKING_UPSTAIRS | 0.9342 | 0.9639 | 0.9488 | 471 |
| WALKING_DOWNSTAIRS | 0.9848 | 0.9262 | 0.9546 | 420 |
| SITTING | 0.9623 | 0.8839 | 0.9214 | 491 |
| STANDING | 0.9051 | 0.9680 | 0.9355 | 532 |
| LAYING | 0.9963 | 1.0000 | 0.9981 | 537 |
| macro avg | 0.9569 | 0.9536 | 0.9546 | 2947 |
| weighted avg | 0.9563 | 0.9552 | 0.9551 | 2947 |

![Figure 3. Precision, recall and F1 per activity for SVM_RBF.](figures/fig05_per_class_precision_recall_f1_best_model.png)

*Figure 3. Precision, recall and F1 per activity for SVM_RBF.*

**Sanity check of the baseline.** The Dummy model predicts LAYING for every window, so its accuracy equals the LAYING share of the test set (537/2947 = 0.1822) and its macro recall is 1/6; both match the artifacts.

## 16. Model comparison

**Table 12. Differences between neighbouring models in the test-score ranking (derived from Table 10).**

| Better model | Next model | Accuracy difference | Macro-F1 difference |
|---|---|---|---|
| SVM_RBF | RandomForest | +0.0282 | +0.0294 |
| RandomForest | KNN | +0.0363 | +0.0373 |
| KNN | DecisionTree | +0.0193 | +0.0188 |
| DecisionTree | Dummy | +0.6892 | +0.8176 |

![Figure 4. Test accuracy of the five models.](figures/fig03_accuracy_comparison.png)

*Figure 4. Test accuracy of the five models.*

![Figure 5. Test macro-F1 of the five models.](figures/fig04_macro_f1_comparison.png)

*Figure 5. Test macro-F1 of the five models.*

![Figure 6. Per-class test F1 of every model.](figures/fig06_per_class_f1_by_model.png)

*Figure 6. Per-class test F1 of every model.*

The ranking is the same under accuracy, macro-F1 and the training-only cross-validation score: SVM_RBF, RandomForest, KNN, DecisionTree, Dummy. All four real models are far above the baseline. SVM_RBF leads the next model by 0.0282 accuracy. The comparison is fair in the sense required by the course brief: identical split, identical folds, identical scaler, identical selection metric, fixed seed. It is **not** a statistical-significance claim: only one train/test split and nine test participants are available, and no significance test was run.

**Table 13. Post-hoc descriptive test accuracy per held-out participant, computed from the frozen predictions file (no model was re-run; not used for selection).**

| Subject | Windows | SVM_RBF | RandomForest | KNN | DecisionTree |
|---|---|---|---|---|---|
| 2 | 302 | 0.977 | 0.934 | 0.924 | 0.904 |
| 4 | 317 | 0.968 | 0.934 | 0.905 | 0.883 |
| 9 | 288 | 0.896 | 0.865 | 0.868 | 0.708 |
| 10 | 294 | 0.905 | 0.854 | 0.816 | 0.823 |
| 12 | 320 | 0.966 | 0.959 | 0.891 | 0.900 |
| 13 | 327 | 0.982 | 0.954 | 0.902 | 0.954 |
| 18 | 364 | 0.970 | 0.879 | 0.852 | 0.904 |
| 20 | 354 | 0.924 | 0.946 | 0.901 | 0.881 |
| 24 | 381 | 0.995 | 0.997 | 0.945 | 0.861 |

Per-participant test accuracy of SVM_RBF ranges from 0.896 to 0.995 (mean 0.953), which shows that a single overall number hides between-participant differences and that the overall score depends on which people are in the test set.

## 17. Confusion matrix analysis

![Figure 7. Six-class confusion matrix of SVM_RBF on the test set (counts and row percentages).](figures/fig01_confusion_matrix_best_model.png)

*Figure 7. Six-class confusion matrix of SVM_RBF on the test set (counts and row percentages).*

Rows are true activities and columns are predicted activities; every row sums to the class support. For SVM_RBF: LAYING is recognised perfectly (537/537); the three walking classes are recognised with recall 0.980, 0.964 and 0.926; the static postures SITTING and STANDING have recall 0.884 and 0.968. Errors concentrate in two blocks: the static-posture pair (SITTING/STANDING) and the dynamic walking trio. There are almost no errors between a static and a dynamic class.

![Figure 8. Confusion matrices of all five models (same colour scale: share of the true class).](figures/fig02_confusion_matrices_all_models.png)

*Figure 8. Confusion matrices of all five models (same colour scale: share of the true class).*

**Table 14. Confusion matrix of SVM_RBF (source: outputs/confusion_matrices.json).**

| True class (rows) / Predicted (columns) | WALKING | WALKING_UPSTAIRS | WALKING_DOWNSTAIRS | SITTING | STANDING | LAYING |
|---|---|---|---|---|---|---|
| WALKING | 486 | 6 | 4 | 0 | 0 | 0 |
| WALKING_UPSTAIRS | 15 | 454 | 2 | 0 | 0 | 0 |
| WALKING_DOWNSTAIRS | 6 | 25 | 389 | 0 | 0 | 0 |
| SITTING | 0 | 1 | 0 | 434 | 54 | 2 |
| STANDING | 0 | 0 | 0 | 17 | 515 | 0 |
| LAYING | 0 | 0 | 0 | 0 | 0 | 537 |

## 18. Error analysis

**Table 15. Most frequent errors of SVM_RBF (source: reports/tables/error_analysis_best_model.csv).**

| True activity | Predicted as | Count | % of true class |
|---|---|---|---|
| SITTING | STANDING | 54 | 11.00 |
| WALKING_DOWNSTAIRS | WALKING_UPSTAIRS | 25 | 5.95 |
| STANDING | SITTING | 17 | 3.20 |
| WALKING_UPSTAIRS | WALKING | 15 | 3.18 |
| WALKING | WALKING_UPSTAIRS | 6 | 1.21 |
| WALKING_DOWNSTAIRS | WALKING | 6 | 1.43 |
| WALKING | WALKING_DOWNSTAIRS | 4 | 0.81 |
| SITTING | LAYING | 2 | 0.41 |

![Figure 9. The ten most frequent classification errors of SVM_RBF.](figures/fig08_most_frequent_errors_best_model.png)

*Figure 9. The ten most frequent classification errors of SVM_RBF.*

SVM_RBF misclassifies 132 of 2,947 test windows. The single largest confusion, SITTING predicted as STANDING (54 windows, 11.0% of sitting), accounts for 40.9% of all its errors; the reverse direction adds 17. Together, SITTING/STANDING confusions account for 53.8% of its errors. The second group is WALKING_DOWNSTAIRS predicted as WALKING_UPSTAIRS (25) and WALKING_UPSTAIRS predicted as WALKING (15).

**Table 16. SITTING/STANDING confusions per model (derived from outputs/confusion_matrices.json).**

| Model | SITTING<->STANDING errors | Share of its test errors |
|---|---|---|
| SVM_RBF | 71 | 53.8% |
| RandomForest | 93 | 43.3% |
| KNN | 130 | 40.4% |
| DecisionTree | 182 | 48.0% |
| Dummy | 0 | n/a (predicts one class) |

## 19. Interpretation and discussion

**What the evidence supports.** Under this protocol the RBF-SVM recognises activities in windows from unseen participants better than the Random Forest, KNN and Decision Tree, and all of them beat the baseline by a wide margin. The ordering is consistent across accuracy, macro-F1 and cross-validation.

**Why the SVM may have performed best (plausible, not tested).** After standardisation the 561 features are correlated and the class boundaries are probably smooth and non-linear; a margin-based RBF kernel can model such boundaries with a few well-regularised parameters. A single decision tree uses axis-aligned thresholds and overfits, a forest reduces that variance but still splits one feature at a time, and KNN weights all 561 standardised features equally in Euclidean distance, which can dilute informative features. No ablation was run, so these remain hypotheses.

**Why SITTING and STANDING are confused.** Both are static postures with almost no body motion, so the motion-related features carry little information. With a waist-mounted phone the main difference is the slight change in torso orientation relative to gravity, which is small and varies between people and how the phone sits. LAYING, in contrast, changes the gravity direction strongly, which matches its near-perfect recognition. As exploratory support, the largest Random Forest importances (Figure 10) are gravity-orientation features such as tGravityAcc means, minima and angles to the gravity vector. Impurity importance is descriptive and model-specific; it does not show that these features cause the activity or explain the SVM.

![Figure 10. Exploratory RandomForest impurity importances (top 20). Not causal and not an explanation of the selected SVM.](figures/fig10_randomforest_feature_importance_exploratory.png)

*Figure 10. Exploratory RandomForest impurity importances (top 20). Not causal and not an explanation of the selected SVM.*

**Cross-validation versus test.** Every model scored lower in training-only cross-validation than on the test set (Figure 2), for example SVM_RBF: 0.9042 versus 0.9546. Possible reasons, none of which were tested, are that each CV fold trains on only about two thirds of the 21 training participants, so the final model has more data and more diverse people, and that the nine test participants may happen to be easier. The size of the gap should not be read as evidence about real-world performance.

**What the evidence does not prove.** It does not prove the SVM is significantly better than the Random Forest, does not show performance for new devices, body positions, sampling conditions or populations, does not establish why any feature matters, and does not show future-activity prediction.

## 20. Limitations and threats to validity

- **Few participants.** Only 30 people, nine in the test set; per-participant accuracy varies (Table 13), windows are correlated, and no confidence interval or significance test was computed.
- **One split, one seed.** The official split gives a single estimate; repeated participant-level resampling was not performed.
- **Cross-validation variability is only indicative.** Fold-level scores are reported (Table 8a), but only 3 folds are used, each fold has 7 participants, and no confidence interval or significance test was computed.
- **Small, edge-touching grids.** Several selected values sit on grid edges; better configurations may exist. Search budgets differ slightly (4 to 8 candidates).
- **Precomputed features.** Features were engineered and normalised by the dataset authors; the project cannot audit that step and did not use raw signals.
- **Single device and placement.** All data come from one waist-mounted phone model; transfer to other phones, positions or people is untested.
- **Controlled labels.** Activities were performed in a protocol; real-life activity is less cleanly separated, and window-level classification ignores context over time.
- **Syllabus coverage unconfirmed.** The supplied course brief requires approved-syllabus methods, but the syllabus was not available; instructor confirmation is outstanding.
- **LO3 not demonstrated.** The brief lists an unsupervised learning outcome (LO3); this supervised project does not provide that evidence (Appendix A).
- **Software environment.** Results were produced with the pinned versions in Table 5; other versions may change numbers slightly.

## 21. Conclusion and future work

A leakage-safe, reproducible pipeline compared a baseline and four taught classifiers on the official UCI HAR split. The cross-validation-selected SVM_RBF reached test accuracy 0.9552 and macro-F1 0.9546 (baseline: 0.1822 and 0.0514). Most remaining errors separate SITTING from STANDING and the three walking variants from each other. The evidence supports the stated ranking for this dataset and protocol; it does not support claims of statistical significance, causal explanation, generalisation to other settings or future-activity prediction.

**Future work (not done here):** extend the fold-level CV spread with more folds or repeated participant-level resampling; widen the hyper-parameter grids; add a paired test across participants; study the static-posture confusion with additional orientation features; and, if approved, add the supplementary clustering analysis described in Appendix A.

## 22. References

- [1] Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). A Public Domain Dataset for Human Activity Recognition Using Smartphones. 21st European Symposium on Artificial Neural Networks (ESANN 2013). UCI Machine Learning Repository, DOI 10.24432/C54S4K. https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
- [2] Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825-2830.
- [3] Cortes, C., & Vapnik, V. (1995). Support-vector networks. Machine Learning, 20(3), 273-297.
- [4] Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32.
- [5] Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984). Classification and Regression Trees. Wadsworth.
- [6] Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. IEEE Transactions on Information Theory, 13(1), 21-27.
- [7] Harris, C. R. et al. (2020). Array programming with NumPy. Nature, 585, 357-362.
- [8] McKinney, W. (2010). Data structures for statistical computing in Python. Proceedings of the 9th Python in Science Conference, 56-61.
- [9] Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. Computing in Science & Engineering, 9(3), 90-95.
- [10] Creative Commons. Attribution 4.0 International (CC BY 4.0). https://creativecommons.org/licenses/by/4.0/
- [11] MSA University, CSE Department. CSE383 Data Mining, Course Project brief, Fall 2026 / S91 (Course_Project.pdf).

## Appendix A. Learning-outcome mapping and syllabus compliance

**Table A1. Mapping to the learning outcomes listed in the course brief [11].**

| Outcome (course brief) | Evidence in this project | Status |
|---|---|---|
| LO1 (A4): contemporary technologies for preprocessing and analysis; justify representation and preprocessing choices | Sections 7 to 9 (unit of analysis, validation, leakage-safe StandardScaler in a Pipeline, use of authors' features); evidence matrix rows E04 to E07 | Addressed |
| LO2 (B4): evaluate performance and suitability of classification models for a specific application | Sections 12 to 19 (baseline, four methods, fair protocol, macro metrics, confusion and error analysis) | Addressed |
| LO3 (B4): measure performance of unsupervised data-mining models for a specific application | This is a supervised (Track S) project and contains no unsupervised model. It does NOT demonstrate LO3. | Not demonstrated |
| LO4 (C4): solve a field problem with appropriate methods in a computer-based application | Whole project: activity recognition solved with a reproducible Python application (repository, run.bat) | Addressed |

**Syllabus compliance.** The brief says to use only methods inside the approved CSE383 syllabus unless a bounded extension is approved. The supplied materials contain the project brief only, not the syllabus or lecture list, so it is **not confirmed** that Decision Tree, KNN, Random Forest and SVM (RBF) are all covered; no approval is claimed. The brief does name K-means as the Track U method, which indicates K-means is part of the course, but whether an unsupervised supplement is accepted inside a Track S submission is for the instructor to decide.

**Optional LO3 supplement (proposal only; not implemented, no results exist).** If the instructor confirms it is relevant and approved, add a separate clustering analysis that never alters the supervised results: standardise the training features inside a fitted pipeline; run K-means for several plausible K (for example 2 to 10) with fixed seeds; compare K by internal validation (inertia/elbow and silhouette) and cluster sizes; check stability across seeds or participant-grouped subsamples; use the true labels only diagnostically (for example adjusted Rand index) and never for fitting.

## Appendix B. Reproducibility summary

**Public repository:** https://github.com/theEvile/CSE383-Human-Activity-Recognition (branch main). It holds the code, tests, frozen outputs, report sources and this submission package, and excludes the raw dataset. The frozen run was produced from local commit 0fedc8a0c605; the public repository starts from a single upload commit of the same files, so that hash does not appear in its history.

Full instructions are in submission/REPRODUCIBILITY.md. In short, from the project folder on Windows: extract the official UCI archive into data/raw/, run setup.bat, then run.bat. The frozen candidate is git commit 0fedc8a0c605 with dataset SHA-256 ed17e2629b33d734...; outputs are in outputs/, models/ and reports/.
