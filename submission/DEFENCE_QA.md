# Defence Q&A - Likely Instructor Questions

Answers use only the frozen results (`outputs/`). Where the honest answer is "we did not test that", say so. Each member must be able to answer in their own words.

## Bounded elements (pick one each; record it in `contribution_log.md`)

| Candidate element | Explain | Interpret | Modify / diagnose |
|---|---|---|---|
| A. Leakage control (`src/preprocessing.py`, `tests/test_pipeline.py`) | Scaler inside the Pipeline, fitted per training fold | Why scores would be optimistic if fitted on all data | Show the leakage test fail on a copy that fits the scaler on train+test |
| B. Participant-grouped CV (`src/train.py`) | GroupKFold by participant | Why plain k-fold inflates scores with overlapping windows | Change folds in a copy; explain what changes and why test must stay untouched |
| C. Metrics and confusion matrix (`src/evaluate.py`) | Definitions of macro P/R/F1 and the matrix | What the SITTING row of SVM_RBF says | Recompute a metric by hand from `confusion_matrices.json` |
| D. Validation (`src/validation.py`) | The checks | What PASS guarantees and does not | Corrupt a synthetic copy (overlap a participant) and show the stop message |
| E. Model comparison (`outputs/model_comparison.csv`) | Why the ranking is fair | CV score versus test score | Explain why test scores must not choose the model |

## Dataset and task

**Q1. What is the unit of analysis?** One 2.56 s window of smartphone accelerometer/gyroscope data, represented by 561 precomputed features. 10,299 windows, 30 participants.

**Q2. What are the six classes?** WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS (dynamic) and SITTING, STANDING, LAYING (static postures). Label IDs 1 to 6 as in `activity_labels.txt`.

**Q3. Do you predict future activity?** No. We classify the activity represented by the current window; no forecasting was done or evaluated.

**Q4. Why keep the official split?** It separates participants (21 train, 9 test). Windows from one person are highly similar (50% overlap), so a random split would put near-duplicates on both sides and inflate scores.

**Q5. Is there a validity risk?** Yes: few participants, so the score depends on who is in the test set. Per-participant SVM accuracy ranges from 0.896 to 0.995 (report Table 13).

## Methods

**Q6. Describe the five models.** Dummy: always predicts the most frequent class (LAYING). Decision Tree: threshold rules on single features. KNN: vote of the 9 nearest training windows (distance-weighted). Random Forest: 200 decorrelated trees averaged. SVM-RBF: maximum-margin classifier with a radial kernel (C = 10, gamma = 0.001).

**Q7. Why does the pipeline use a scaler, and how is leakage avoided?** KNN and SVM are distance/kernel based, so feature scales matter. The scaler is the first step of the Pipeline, so it is fitted on each training fold only and, for the final model, on the full training set only. A test checks that its statistics equal training-only statistics.

**Q8. How were hyper-parameters chosen?** Grid search on the training set with 3-fold GroupKFold grouped by participant, scoring macro-F1. The test set played no part.

**Q9. What if a selected value is at the edge of the grid?** Several are (SVM C = 10, KNN k = 9, forest depth 20). The grids were small, so better settings may exist; we report this as a limitation rather than claiming optimal tuning.

**Q10. Is the comparison fair?** Same split, same folds, same scaler, same metric, same seed. Search budgets differ slightly (4 to 8 candidates). We did not run a significance test.

## Metrics and results

**Q11. Why macro precision/recall/F1?** They weight all six classes equally, so a model cannot hide weak classes behind big ones. The baseline shows why: accuracy 0.1822 but macro-F1 0.0514.

**Q12. What are your results?** Test accuracy / macro-F1: SVM_RBF 0.9552 / 0.9546; RandomForest 0.9270 / 0.9252; KNN 0.8907 / 0.8878; DecisionTree 0.8714 / 0.8690; Dummy 0.1822 / 0.0514.

**Q13. CV score versus test score?** CV macro-F1 (training only, mean of 3 folds) was lower for every model (SVM 0.9042 versus 0.9546 on test). Plausible reasons, untested: each CV fold trains on about two thirds of the participants, and the nine test participants may be easier. The two numbers are different evidence and are never mixed.

**Q14. Where is the CV variability?** Table 8a in the report (`submission/tables/cv_fold_scores.csv`, `cv_fold_summary.csv`): three subject-grouped folds, training data only, each fold mean equal to the frozen CV mean. SVM_RBF ranges 0.8849 to 0.9362 (SD 0.0279); RandomForest 0.8521 to 0.9196 (SD 0.0343). The ranges overlap, so the CV evidence alone does not prove the SVM is better. With 3 folds the SD is indicative only.

## Interpretation

**Q15. Why did the SVM do best?** Hypothesis, not tested: after standardisation the RBF kernel can fit smooth non-linear boundaries in a high-dimensional, correlated feature space, while a single tree overfits, a forest still splits one feature at a time, and KNN weights all 561 features equally. No ablation was run.

**Q16. Read the confusion matrix.** Rows are true activities, columns predictions. For SVM_RBF the diagonal holds 2,815 of 2,947 windows. LAYING is perfect (537/537). The largest error is SITTING predicted as STANDING (54 of 491 = 11.0%), then WALKING_DOWNSTAIRS as WALKING_UPSTAIRS (25 of 420 = 6.0%).

**Q17. Why are sitting and standing confused?** Both are static, so motion features carry little signal; the difference is mainly a small torso-orientation change relative to gravity with a waist-mounted phone, which varies between people. LAYING changes gravity direction a lot, so it is easy. Gravity-based features also dominate the Random Forest importances. That is consistent with this explanation but is not proof of it.

**Q18. Does feature importance show causation?** No. Impurity importance is descriptive and model-specific; it describes the Random Forest, not the selected SVM.

## Limitations and integrity

**Q19. What does the evidence not prove?** That SVM is significantly better than Random Forest (one split, nine test participants, no test), that it works for other phones, positions or people, or any future-activity prediction.

**Q20. Improvements?** Report fold-level and repeated participant-level resampling variability, widen the grids, add a paired test across participants, try orientation-focused features for the static pair.

**Q21. Is the work reproducible?** Yes: pinned versions, seed 42, run manifest with commit `0fedc8a`, dataset SHA-256 `ed17e262...4c9b`, `setup.bat` and `run.bat`, 17 tests passed on Windows.

**Q22. Did you use AI?** Yes; disclosed in `submission/AI_USAGE.md`. We reviewed the work and can explain it; AI output is not evidence, the executed results are.

**Q23. Is LO3 covered? Are the methods in the syllabus?** LO3 (unsupervised) is not demonstrated by this supervised project. We will ask the instructor whether it is expected and whether all four methods are inside the approved syllabus; we do not claim approval.
