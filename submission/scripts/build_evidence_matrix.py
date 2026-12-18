"""Write submission/evidence_matrix.csv and verify every cited artifact path exists.

Column 'Exact evidence artifact' holds ONLY file paths (relative to the project root, ';'-separated; a
'::name' suffix selects a test). Report sections are cited in 'Project implementation'.
Run from the project root:  python submission/scripts/build_evidence_matrix.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = "submission/Technical_Report.pdf;submission/Technical_Report.md"
HDR = ["ID", "Requirement (source)", "Project implementation", "Exact evidence artifact", "Verification method", "Status", "Limitations / outstanding work"]

ROWS = [
 ["E01", "Dataset provenance (brief: Minimum Technical Evidence)", "Official UCI source, DOI, creators, retrieval and SHA-256 recorded (report Section 6).", "outputs/dataset_validation.json;outputs/run_manifest.json;src/metadata.py", "Open JSON; compare SHA-256 with the frozen record.", "PASS", "SHA-256 is a project-defined hash over the nine required files, not the ZIP hash (stated in report)."],
 ["E02", "Licence and attribution (CC BY 4.0)", "Attribution and licence stated in report Section 6, README and dashboard; dataset not redistributed.", "README.md;submission/Technical_Report.md;submission/dashboard/index.html", "Read the attribution sections.", "PASS", "Dataset-collection details are relayed from the dataset authors' documentation, not re-verified (stated in report)."],
 ["E03", "Unit of analysis and task/target", "One 2.56 s window; six activity labels (report Sections 4 and 7).", "submission/Technical_Report.md;src/data_loader.py", "Read Sections 4 and 7; mapping checked against activity_labels.txt by the validator.", "PASS", "-"],
 ["E04", "Inclusion/exclusion logic", "All 10,299 windows kept; none removed, re-coded or imputed (report Sections 7 and 9).", "outputs/dataset_validation.json;submission/Technical_Report.md", "Row counts and no-NaN check in the validation report.", "PASS", "-"],
 ["E05", "One material validity risk", "Participant dependence and overlapping windows; mitigated by the official split and participant-grouped CV (report Sections 7, 11, 20).", "submission/Technical_Report.md;src/train.py", "Code inspection: GroupKFold with subject groups.", "PASS", "Residual risk: only nine test participants."],
 ["E06", "Dataset validation before training", "Validator checks files, dimensions, labels, finiteness, participant disjointness.", "src/validation.py;outputs/dataset_validation.json;tests/test_data_integrity.py", "Validation status PASS recorded; test suite includes real-data tests.", "PASS", "Real-data tests were run on the students' machine (FREEZE_RECORD); not re-run by the assistant (dataset not available there)."],
 ["E07", "Leakage-safe preprocessing (brief: Minimum Technical Evidence)", "StandardScaler inside every Pipeline; fitted on training folds only (report Section 9).", "src/preprocessing.py;src/train.py;tests/test_pipeline.py::test_no_preprocessing_leakage;tests/test_pipeline.py::test_final_model_scaler_fit_on_train_only", "Tests compare scaler statistics with training-only statistics; code inspection.", "PASS", "Authors' own [-1,1] normalisation precedes the project and cannot be audited."],
 ["E08", "Meaningful baseline/reference", "DummyClassifier(most_frequent), tuned and evaluated like the other models.", "outputs/model_comparison.csv;outputs/confusion_matrices.json", "Baseline accuracy equals the LAYING test share (0.1822); checked by the audit script.", "PASS", "-"],
 ["E09", "At least two taught methods under one protocol (Track S)", "Decision Tree, KNN, Random Forest, SVM-RBF compared with the baseline.", "src/train.py;outputs/model_comparison.csv;outputs/run_manifest.json", "All five models present in the comparison table; parameters in the manifest.", "PASS", "Whether each method is in the approved syllabus is covered by E10."],
 ["E10", "Use only approved-syllabus methods (Project Rules)", "Decision Tree, KNN, Random Forest and SVM-RBF are kept. Syllabus coverage is pending instructor verification.", "submission/Technical_Report.md;submission/LEARNING_OUTCOMES.md", "No syllabus or approval evidence is held; none is claimed.", "HOLD", "Pending instructor verification that the four methods are in the approved syllabus."],
 ["E11", "Fair comparison protocol (same split, no fair-comparison claims otherwise)", "Identical official split, identical GroupKFold folds, identical scaler, identical metric, fixed seed (report Sections 11 and 16).", "src/train.py;outputs/run_manifest.json", "Code inspection: one data object, one fold object, shared pipeline builder.", "PASS", "Search budgets differ slightly (4 to 8 candidates); no significance test."],
 ["E12", "Do not tune on the final test set", "Tuning and model selection use training data only; test used once afterwards.", "src/train.py;outputs/run_manifest.json", "Code inspection: tune_and_fit receives only training arrays; selection uses cv_f1_macro.", "PASS", "-"],
 ["E13", "Imbalance-aware metric when appropriate", "Macro precision, recall and F1 plus weighted F1 (report Section 14).", "outputs/test_metrics.json;outputs/model_comparison.csv", "Metric recomputed from predictions.csv by the audit script.", "PASS", "-"],
 ["E14", "Task-appropriate evaluation: more than one number", "Accuracy, macro P/R/F1, weighted F1, per-class report, 6x6 confusion matrix per model.", "outputs/test_metrics.json;outputs/classification_reports.json;outputs/confusion_matrices.json", "Audit script cross-checks matrices, reports and predictions.", "PASS", "-"],
 ["E15", "Variability/uncertainty for cross-validated evidence (brief: Minimum Technical Evidence)", "Per-fold macro-F1 (3 subject-grouped folds, training data only) with mean, SD, min and max for all five models; report Table 8a and dashboard.", "submission/tables/cv_fold_scores.csv;submission/tables/cv_fold_summary.csv;submission/scripts/cv_fold_variability.py;outputs/model_comparison.csv", "Fold values supplied by the students from their own run; the report build asserts every fold mean equals the frozen cv_f1_macro (tolerance 1e-9); the assistant did not re-run the script (no dataset).", "PASS", "Only three folds (7 participants each), so the SD is indicative; no confidence interval or significance test. SVM and RandomForest fold ranges overlap."],
 ["E16", "Uncertainty of the final test result (supporting)", "Post-hoc per-participant test accuracy from the frozen predictions file (report Table 13); no confidence interval.", "outputs/predictions.csv;submission/Technical_Report.md", "Audit script recomputes per-participant accuracy.", "PASS", "Descriptive only; nine participants; no significance test; not used for selection."],
 ["E17", "Six-class confusion matrix with real class names", "One 6x6 matrix per model; heatmaps and tables.", "outputs/confusion_matrices.json;submission/figures/fig01_confusion_matrix_best_model.png;submission/figures/fig02_confusion_matrices_all_models.png", "Audit script: shape 6x6, sums to 2,947, labels equal the official names.", "PASS", "-"],
 ["E18", "Error analysis", "Top confusions table/figure; SITTING/STANDING analysis (report Section 18).", "reports/tables/error_analysis_best_model.csv;submission/figures/fig08_most_frequent_errors_best_model.png", "Counts recomputed from the confusion matrix by the audit script.", "PASS", "Explanations for the confusions are hypotheses, not tested."],
 ["E19", "Reproducibility record: data identity, code, environment, seeds, split, preprocessing, final configuration", "Run manifest plus REPRODUCIBILITY.md.", "outputs/run_manifest.json;submission/REPRODUCIBILITY.md;requirements.txt", "Manifest fields checked by tests and the audit script.", "PASS", "-"],
 ["E20", "Exact submitted candidate reproduces from documented setup (Final Submission Gate)", "setup.bat and run.bat; frozen run recorded PASS on the students' Windows machine.", "setup.bat;run.bat;FREEZE_RECORD.txt;README.md", "FREEZE_RECORD shows PASS with the committed code. Assistant verified clean installs and a full synthetic-data pipeline run on Linux only.", "PASS", "Not re-run on Windows by the assistant. A fresh clone should be re-run once before the demo."],
 ["E21", "Deterministic seeds", "Seed 42 for NumPy, trees, forest, SVM; deterministic GroupKFold.", "outputs/run_manifest.json;tests/test_pipeline.py::test_pipeline_reproducible", "Reproducibility test runs the pipeline twice and compares predictions.", "PASS", "Reproducibility across different library versions is not guaranteed."],
 ["E22", "Dependency record", "Pinned requirements verified to resolve for CPython 3.11 to 3.13 (Windows wheels).", "requirements.txt;outputs/run_manifest.json", "Clean-venv install and pip check (assistant sandbox, Python 3.11 and 3.13, Linux).", "PASS", "Windows install itself was performed by the students."],
 ["E23", "Automated tests", "17 tests: 15 synthetic-data tests plus 2 real-data tests.", "tests/test_data_integrity.py;tests/test_pipeline.py;tests/test_evaluation.py;FREEZE_RECORD.txt", "FREEZE_RECORD reports 17 passed; assistant re-ran the suite without the dataset: 15 passed, 2 skipped (the two real-data tests).", "PASS", "The 17-pass result is taken from the students' record."],
 ["E24", "Bounded conclusion", "States what the evidence supports and what it does not prove (report Sections 19 and 21).", "submission/Technical_Report.md", "Read Sections 19 and 21.", "PASS", "-"],
 ["E25", "At least one limitation/failure mode", "Ten limitations listed (report Section 20); SITTING/STANDING failure mode analysed.", "submission/Technical_Report.md", "Read Section 20.", "PASS", "-"],
 ["E26", "No causation claims from feature importance (Project Rules)", "Importance figure labelled exploratory and non-causal; not used to explain the SVM.", "submission/figures/fig10_randomforest_feature_importance_exploratory.png;submission/Technical_Report.md", "Read figure note and Section 19.", "PASS", "-"],
 ["E27", "No fabricated data, results, citations (Project Rules)", "All numbers read from frozen artifacts; hashes of frozen files recorded; references are real published works.", "submission/frozen_artifacts.sha256;submission/FINAL_AUDIT.md", "Audit script: hashes unchanged; report metrics recomputed from predictions.", "PASS", "Students should re-check reference details against the original sources before submitting."],
 ["E28", "AI/tool use disclosed (Project Rules)", "AI_USAGE.md separates AI assistance from execution-verified work.", "submission/AI_USAGE.md", "Read the document.", "PASS", "Students must confirm it matches what they actually did and be able to defend the work."],
 ["E29", "Deliverable 1: repository/notebook with code, dependency record, seeds, concise README", "Modular src/, tests/, run.bat, setup.bat, requirements.txt, README.", "README.md;src/train.py;requirements.txt;run.bat;setup.bat", "Inspection; frozen run PASS.", "PASS", ""],
 ["E30", "Deliverable 2: technical report", "17-page PDF and Markdown in the course-brief layout.", "submission/Technical_Report.pdf;submission/Technical_Report.md", "Audit script: PDF opens, text contains frozen metrics, figures exist.", "HOLD", "Complete including CV variability (E15); only the syllabus confirmation (E10) is outstanding."],
 ["E31", "Deliverable 3: evidence matrix", "This file.", "submission/evidence_matrix.csv", "Audit script: all cited artifact paths exist.", "PASS", "Contains HOLD rows by design."],
 ["E32", "Deliverable 4: contribution log with per-member owned tasks and evidence", "Mohamed Wessam and Ramez Rafaat; proposed even split (8 work areas each, cross-reviewed) with evidence files and verification status.", "submission/contribution_log.md", "The split is a proposal; no completed work is asserted beyond the verified artifacts.", "HOLD", "Both members must confirm or edit the proposed split and bounded elements."],
 ["E33", "Deliverable 5: frozen candidate demonstrated in W15", "Short demo walkthrough with exact commands, using the frozen outputs and the static dashboard.", "submission/DEMO_GUIDE.md;submission/dashboard/index.html;outputs/run_manifest.json", "The demonstration has not taken place and is not claimed.", "HOLD", "To be delivered in W15."],
 ["E34", "Every member explains, interprets, and modifies/diagnoses one bounded element", "No separate presentation planned. Concise defence Q&A guide (methodology, model comparison, metrics, limitations) and proposed bounded elements.", "submission/DEFENCE_QA.md;submission/contribution_log.md", "No defence has taken place and none is claimed.", "HOLD", "Each member confirms and rehearses their element; the instructor assesses it."],
 ["E35", "LO1 (A4): preprocessing and representation choices justified", "Report Sections 7 to 9; Appendix A.", "submission/Technical_Report.md;src/preprocessing.py", "Read Appendix A.", "PASS", "-"],
 ["E36", "LO2 (B4): evaluate classification models for an application", "Report Sections 12 to 19.", "submission/Technical_Report.md;outputs/model_comparison.csv", "Read Appendix A.", "PASS", "-"],
 ["E37", "LO3 (B4): measure unsupervised models for an application", "Not demonstrated; no clustering or new experiment was added. Kept unresolved.", "submission/Technical_Report.md;submission/LEARNING_OUTCOMES.md", "Appendix A and LEARNING_OUTCOMES.md state this; not marked N/A without confirmation.", "HOLD", "Pending instructor clarification of whether LO3 is expected under Track S."],
 ["E38", "LO4 (C4): solve a field problem in a computer-based application", "Reproducible Python application for activity recognition.", "README.md;run.bat;src/train.py", "Inspection; frozen run PASS.", "PASS", "-"],
 ["E39", "Threshold choice inside training/validation evidence (Track S)", "No decision threshold is used: predictions are the arg-max class of each model.", "src/evaluate.py", "Code inspection.", "NOT APPLICABLE", "-"],
 ["E40", "Clustering evidence: K selection, internal validation, cluster sizes, stability (Track U)", "Track S project; no clustering performed.", "submission/LEARNING_OUTCOMES.md", "-", "NOT APPLICABLE", "See E37 for the LO3 question."],
 ["E41", "Association rules as supporting analysis (optional)", "Not used.", "submission/Technical_Report.md", "-", "NOT APPLICABLE", "-"],
 ["E42", "Frozen experiment artifacts unchanged by the submission step", "SHA-256 of every frozen artifact recorded before the work and re-checked at the end.", "submission/frozen_artifacts.sha256;submission/FINAL_AUDIT.md", "sha256sum -c at audit time.", "PASS", "Covers the artifacts supplied in the archive; source files were not part of it."],
 ["E43", "Supplementary: static dashboard (requested by the students; not a course requirement)", "Self-contained HTML built from frozen artifacts.", "submission/dashboard/index.html;submission/scripts/build_dashboard.py", "Opened in headless Chromium: no console errors; model selector works.", "PASS", "-"],
]


def main() -> int:
    bad = []
    for r in ROWS:
        assert len(r) == len(HDR), r[0]
        if r[5] not in ("PASS", "HOLD", "NOT APPLICABLE"):
            bad.append((r[0], "status"))
        for p in r[3].split(";"):
            p = p.strip().split("::")[0]
            if p and not (ROOT / p).exists():
                bad.append((r[0], p))
    out = ROOT / "submission" / "evidence_matrix.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(HDR)
        w.writerows(ROWS)
    counts = {s: sum(1 for r in ROWS if r[5] == s) for s in ("PASS", "HOLD", "NOT APPLICABLE")}
    print("wrote", out, counts)
    if bad:
        print("MISSING/INVALID:", bad)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
