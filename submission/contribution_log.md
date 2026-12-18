# Contribution Log - CSE383 Course Project

**Project:** Human Activity Recognition Using Smartphone Sensors (Track S)
**Team:** Mohamed Wessam (ID 246423); Ramez Rafaat (ID 247585)
**Date prepared:** 18 December 2026

> **PROPOSED, NOT CONFIRMED.** The split below is a proposed even division of responsibilities (8 work areas each, with each member cross-reviewing the other's areas).
> **Both members must confirm or edit it before submission.** "Owner" means the student who reviews, understands and can defend the item, not who typed it.
> Nothing here is a claim that a defence or demo has taken place.

**Confirmation:** Mohamed Wessam: [ ] confirmed   Ramez Rafaat: [ ] confirmed   Date: __________

## Contribution table

| # | Work area | Actual work performed | Evidence / relevant files | Proposed owner (confirm) | Verification status |
|---|---|---|---|---|---|
| 1 | Task framing and dataset selection | Track S; UCI HAR dataset with official split; six-class target | Proposed: Ramez Rafaat (cross-review: Mohamed Wessam) | | Documented |
| 2 | Dataset download, extraction and identity | Official ZIP extracted to `data/raw/`; SHA-256 recorded | Proposed: Mohamed Wessam (cross-review: Ramez Rafaat) | | Verified by run (PASS) |
| 3 | Dataset validation module | Checks for files, dimensions, labels, NaN/inf, participant disjointness | Proposed: Mohamed Wessam (cross-review: Ramez Rafaat) | | Verified by run (PASS) |
| 4 | Data loading and preprocessing pipeline | Loader; StandardScaler inside Pipeline | Proposed: Mohamed Wessam (cross-review: Ramez Rafaat) | | Verified by run (PASS) |
| 5 | Model training and hyper-parameter tuning | Baseline + 4 models; subject-grouped CV on training data | Proposed: Ramez Rafaat (cross-review: Mohamed Wessam) | | Verified by run (PASS) |
| 6 | Evaluation and error analysis | Metrics, confusion matrices, error tables | Proposed: Ramez Rafaat (cross-review: Mohamed Wessam) | | Verified by run (PASS) |
| 7 | Automated tests | 17 tests (15 synthetic-data, 2 real-data) | Proposed: Mohamed Wessam (cross-review: Ramez Rafaat) | | Verified by run (17 passed, student machine) |
| 8 | Windows setup and run scripts; dependency pins | `setup.bat`, `run.bat`, `requirements.txt` (numpy pin corrected for Python 3.11) | Proposed: Mohamed Wessam (cross-review: Ramez Rafaat) | | Verified by run |
| 9 | Freeze of the final experiment | Frozen run: SVM_RBF, git commit 0fedc8a0c605 | Proposed: Ramez Rafaat (cross-review: Mohamed Wessam) | | Verified (hashes) |
| 10 | Report figures | Regenerated from frozen artifacts | Proposed: Ramez Rafaat (cross-review: Mohamed Wessam) | | Verified by inspection |
| 11 | Technical report (PDF and Markdown) | Written in the course-brief layout | Proposed: Ramez Rafaat (cross-review: Mohamed Wessam) | | Pending student review |
| 12 | Static dashboard | Built from frozen artifacts | Proposed: Mohamed Wessam (cross-review: Ramez Rafaat) | | Verified (opens locally) |
| 13 | Evidence matrix | Requirement to artifact mapping | Proposed: Ramez Rafaat (cross-review: Mohamed Wessam) | | Verified (paths exist) |
| 14 | AI-use disclosure | See `AI_USAGE.md` | Proposed: Mohamed Wessam (cross-review: Ramez Rafaat) | | Pending student confirmation |
| 15 | CV fold-variability run | Run `cv_fold_variability.py` on the real data | Proposed: Ramez Rafaat (cross-review: Mohamed Wessam) | | Done (values supplied by students); owner to be filled |
| 16 | Demo and defence preparation | Guide, Q&A, outline prepared | Proposed: Mohamed Wessam (cross-review: Ramez Rafaat) | | Pending rehearsal |

## Individual accountability (student to complete)

The brief requires every member to explain, interpret, and modify or diagnose **one bounded element** during the defence.
Candidate elements are listed in `submission/DEFENCE_QA.md` (section "Bounded elements"). The choices below are **proposed** and must be confirmed by each member:

| Member | Bounded element chosen | What the member will explain | What the member can modify/diagnose live |
|---|---|---|---|
| Mohamed Wessam (246423) | Proposed: leakage-safe Pipeline and subject-grouped CV protocol | Why the scaler is inside the Pipeline; why GroupKFold by participant | Diagnose leakage in a copy (see DEMO_GUIDE) |
| Ramez Rafaat (247585) | Proposed: metrics and confusion-matrix / error analysis | Why macro-F1; the SITTING to STANDING confusion | Recompute a metric from `predictions.csv` |

## Honesty note

Rows 3 to 8 describe code developed with substantial AI assistance (see `AI_USAGE.md`). Review status values record what was verified, not who did the work.
