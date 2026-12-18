# Learning Outcomes and Syllabus Compliance

Source: `Course_Project.pdf` (CSE383 Data Mining, Fall 2026 / S91). Selected track: **Track S, supervised classification**.

## Outcome mapping

| Outcome | Evidence in this project | Status |
|---|---|---|
| **LO1 (A4)** Use contemporary technologies for preprocessing and analysis; justify representation and preprocessing choices | Report Sections 7 to 9; `src/preprocessing.py`; leakage test in `tests/test_pipeline.py` | Addressed |
| **LO2 (B4)** Evaluate performance and suitability of classification/predictive models for a specific application | Report Sections 12 to 19; `outputs/model_comparison.csv`; confusion matrices and error analysis | Addressed |
| **LO3 (B4)** Measure performance of unsupervised data-mining models for a specific application | **None.** This project contains no unsupervised model. It does **not** demonstrate LO3. | **Not demonstrated** |
| **LO4 (C4)** Solve a field problem using appropriate data-mining methods in a computer-based application | Whole project: reproducible activity-recognition application | Addressed |

## Syllabus compliance (not confirmed)

The brief says to use only methods inside the approved CSE383 syllabus unless a bounded extension is approved.

- Methods used: DummyClassifier baseline, Decision Tree, K-Nearest Neighbours, Random Forest, SVM (RBF).
- The supplied materials were the course-project brief only. **No syllabus or lecture list was available**, so coverage of these methods by the course materials is **unverified**. **No approval is claimed.**
- Action: confirm with the instructor/TA (Dr. Ahmed Ayoub / Eng. Dina Magdy), or check against your lecture list, that Decision Tree, KNN, Random Forest and SVM are in scope. If a method is not covered, request a bounded extension.

## LO3 and K-means

- The brief names **K-means** as the method for Track U, so K-means is evidently part of the course. This is the only evidence available; it is not a statement that a K-means supplement is accepted inside a Track S submission.
- Whether Track S is expected to show LO3 evidence is **unknown**. Ask the instructor. Until then the item is **HOLD**.

## Optional supplementary clustering analysis (proposal only; not implemented, no results exist)

Only if the instructor confirms K-means is approved and relevant. It must live in a separate folder/report section and must never alter the supervised results.

1. **Data:** training features only (no test data), the same validated dataset; standardise inside a fitted pipeline.
2. **Method:** K-means with fixed seeds, several initialisations, K from 2 to 10.
3. **K selection:** inertia (elbow) and silhouette score; report cluster sizes for each K.
4. **Stability/sensitivity:** repeat with different seeds and participant-grouped subsamples; compare partitions (for example adjusted Rand index between runs).
5. **Labels diagnostic only:** compare clusters with the six activities (for example adjusted Rand index, contingency table) after fitting; never use labels to choose K or fit.
6. **Reporting:** state that cluster structure is not evidence of activity classes and make no causal claims.
