# AI and Tools Disclosure - CSE383 Course Project

**Project:** Human Activity Recognition Using Smartphone Sensors (Track S)
**Students:** Mohamed Wessam (246423); Ramez Rafaat (247585)

## Statement

The students used **Claude (Anthropic; model Claude Sonnet 5.5) through the Claude chat application** for material parts of this project.
The course brief permits AI support for explanation, debugging, review and documentation when disclosed, and states that
**AI output is not evidence by itself** and that **the students remain responsible** for methodology, provenance, correctness and
reproducibility. The students must be able to explain and defend every part of the submitted work.

## Where AI assistance was used

| Area | AI assistance | Verified by execution? |
|---|---|---|
| Project planning | Turned the course brief and the students' requirements into a project structure, protocol (official split, participant-grouped CV, baseline plus four models) and acceptance criteria. | Not applicable (design); the protocol is checked by tests and the run manifest. |
| Code generation | Generated the Python modules in `src/`, the tests in `tests/`, `setup.bat`, `run.bat`, `requirements.txt` and the submission scripts in `submission/scripts/`. | Yes - see below. |
| Debugging | Diagnosed the `numpy==2.5.3` install failure (NumPy 2.5 needs Python 3.12 or newer; the students use 3.11) and changed it to `numpy==2.4.6`. | Yes - clean installs, see below. |
| Pipeline design | Chose StandardScaler inside a Pipeline, GroupKFold by participant, macro-F1 selection, and the output layout. | Partly - behaviour checked by tests; design choices are judgements. |
| Testing and verification | Wrote the tests; ran them on synthetic data; ran a full-size synthetic-data pipeline; performed clean-environment installs. | Yes. |
| Report, figures and dashboard | Wrote the report text, regenerated the figures from the frozen artifacts, built the dashboard, evidence matrix and this documentation set. | Numbers were read from artifacts and re-checked by the audit script; the prose explanations are not experimentally verified. |

## What was verified by execution

- **By the students, on their Windows machine, with the real dataset:** setup, dataset validation PASS, the full pipeline, and 17 automated tests passed (recorded in `FREEZE_RECORD.txt` and `outputs/run_manifest.json`). The AI never had access to the raw dataset or to the students' computer.
- **By the AI, in its own Linux sandbox:** the test suite on synthetic data (15 passed; the 2 real-data tests skipped without the dataset); a full-size synthetic-data pipeline run; clean-virtual-environment installs of the pinned dependencies on Python 3.11 and 3.13 with `pip check`; resolution of Windows wheels for Python 3.11 to 3.13; report, figure and dashboard builds; and checks that report metrics equal the frozen artifacts (`submission/FINAL_AUDIT.md`).

## What was AI-assisted but NOT independently verified

- The **explanations** in report Section 19 (why the SVM did best, why sitting and standing are confused, CV versus test gap) are plausible hypotheses; no ablation or experiment tested them.
- **Dataset-collection details** (device, sampling rate, window length, participant split, feature naming) are relayed from the dataset authors' documentation from the AI's knowledge and were not re-checked against the dataset README by the AI.
- **References** are real published works, but the students should verify authors, years, volumes and pages against the sources.
- **Syllabus coverage** of the four methods was **not** checked (the syllabus was not available to the AI).
- The AI could not compute cross-validation fold variability itself (dataset unavailable to it); the students ran the supplied script, and the AI only checked that the supplied fold means equal the frozen CV means and that the SDs match.

## What was not changed

The frozen experiment (dataset handling, split, model parameters, test results) was not modified, retrained or re-evaluated during the submission-preparation step; file hashes were checked before and after.

## Student confirmation (to complete)

- [ ] I reviewed this disclosure and it matches how the project was actually produced.
- [ ] I can explain the code, protocol and results without the AI.

Signed: ______________________ (Mohamed Wessam)    ______________________ (Ramez Rafaat)    Date: ____________
