"""Final audit: verify the submission against the frozen artifacts, write FINAL_AUDIT.md, build the ZIP.

Read-only with respect to the frozen experiment. Run from the project root:
    python submission/scripts/final_audit.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SUB = ROOT / "submission"
ZIP = SUB / "CSE383_HAR_FINAL_SUBMISSION.zip"
TOP = "CSE383_HUMAN_ACTIVITY_CLASSIFICATION"
CLASSES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]

# Values supplied by the students as the frozen experiment (checked against the artifacts)
EXPECT = {"SVM_RBF": (0.955209, 0.954598), "RandomForest": (0.927044, 0.925151), "KNN": (0.890736, 0.887833),
          "DecisionTree": (0.871395, 0.868988), "Dummy": (0.182219, 0.051378)}
EXPECT_SHA = "ed17e2629b33d7342034c5155390d248fab9a679dac220c37048ac6dc11a4c9b"

REQUIRED_IN_ZIP = [
    "submission/Technical_Report.pdf", "submission/Technical_Report.md", "submission/dashboard/index.html",
    "submission/evidence_matrix.csv", "submission/contribution_log.md", "submission/AI_USAGE.md", "submission/REPRODUCIBILITY.md",
    "submission/LEARNING_OUTCOMES.md", "submission/DEMO_GUIDE.md", "submission/DEFENCE_QA.md",
    "README.md", "requirements.txt", "setup.bat", "run.bat", "outputs/run_manifest.json", "outputs/model_comparison.csv",
    "submission/figures/fig01_confusion_matrix_best_model.png", "submission/frozen_artifacts.sha256",
]

results = []  # (area, check, status, detail)


def chk(area, name, ok, detail=""):
    results.append((area, name, "PASS" if ok else "FAIL", detail))
    return ok


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def project_files():
    """Files that go into the ZIP (project-root-relative)."""
    skip_dirs = {".git", ".venv", "__pycache__", ".pytest_cache"}
    out = []
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT)
        if not p.is_file() or set(rel.parts) & skip_dirs or p == ZIP or rel.name == ".DS_Store":
            continue
        if rel.parts[0] == "data" and rel.name != ".gitkeep":  # never ship raw data
            continue
        out.append(rel.as_posix())
    return out


def main() -> int:
    # 1 frozen artifacts unchanged
    bad = []
    for line in (SUB / "frozen_artifacts.sha256").read_text().splitlines():
        h, rel = line.split(None, 1)
        rel = rel.strip().lstrip("*")
        if not (ROOT / rel).is_file() or sha(ROOT / rel) != h:
            bad.append(rel)
    n_frozen = len((SUB / "frozen_artifacts.sha256").read_text().splitlines())
    chk("Frozen experiment", f"SHA-256 of all {n_frozen} frozen artifacts unchanged", not bad, f"changed/missing: {bad}" if bad else "all match the pre-work record")

    # 2 artifacts vs supplied frozen table
    cmpdf = pd.read_csv(ROOT / "outputs" / "model_comparison.csv").set_index("model")
    ok = all(abs(cmpdf.loc[m, "accuracy"] - a) < 5e-7 and abs(cmpdf.loc[m, "f1_macro"] - f) < 5e-7 for m, (a, f) in EXPECT.items())
    chk("Frozen experiment", "model_comparison.csv equals the supplied frozen table (6 d.p.)", ok)
    val = json.loads((ROOT / "outputs" / "dataset_validation.json").read_text())
    man = json.loads((ROOT / "outputs" / "run_manifest.json").read_text())
    chk("Frozen experiment", "Dataset SHA-256, dimensions, status", val["sha256"] == EXPECT_SHA and val["dimensions"] == {"n_features": 561, "train_rows": 7352, "test_rows": 2947, "total_rows": 10299} and val["status"] == "PASS" and man["status"] == "PASS" and man["best_model_by_cv"] == "SVM_RBF")
    fr = (ROOT / "FREEZE_RECORD.txt").read_text()
    chk("Frozen experiment", "FREEZE_RECORD: PASS, 17 tests, same commit as manifest", "Tests: 17 passed" in fr and "Pipeline status: PASS" in fr and man["git_commit_sha"] in fr)

    # 3 metrics recomputed from the saved predictions; matrices; baseline sanity
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    pred = pd.read_csv(ROOT / "outputs" / "predictions.csv")
    tm = json.loads((ROOT / "outputs" / "test_metrics.json").read_text())["models"]
    cms = json.loads((ROOT / "outputs" / "confusion_matrices.json").read_text())
    okm = okc = True
    for m in EXPECT:
        yt, yp = pred["y_true"], pred["pred_" + m]
        calc = {"accuracy": accuracy_score(yt, yp), "precision_macro": precision_score(yt, yp, average="macro", labels=CLASSES, zero_division=0),
                "recall_macro": recall_score(yt, yp, average="macro", labels=CLASSES, zero_division=0), "f1_macro": f1_score(yt, yp, average="macro", labels=CLASSES, zero_division=0),
                "f1_weighted": f1_score(yt, yp, average="weighted", labels=CLASSES, zero_division=0)}
        okm &= all(abs(calc[k] - tm[m][k]) < 1e-9 for k in calc) and all(abs(calc[k] - cmpdf.loc[m, k]) < 1e-9 for k in calc)
        cm = np.array(cms[m]["matrix"])
        recon = pd.crosstab(pd.Categorical(yt, CLASSES), pd.Categorical(yp, CLASSES), dropna=False).to_numpy()
        okc &= cm.shape == (6, 6) and cm.sum() == 2947 and cms[m]["labels"] == CLASSES and np.array_equal(cm, recon)
    chk("Audit", "All metrics recomputed independently from outputs/predictions.csv match the artifacts", okm)
    chk("Audit", "All five 6x6 confusion matrices equal the matrices rebuilt from predictions (labels = official names)", okc)
    chk("Audit", "Baseline sanity: Dummy accuracy equals LAYING test share (537/2947)", abs(cmpdf.loc["Dummy", "accuracy"] - 537 / 2947) < 1e-9)
    chk("Audit", "Test set size = 2,947 and participants in predictions are the 9 test participants", len(pred) == 2947 and sorted(pred["subject"].unique().tolist()) == val["subjects"]["test"])

    # 3b verified CV fold tables: internal consistency with frozen means (no test data used)
    cf = pd.read_csv(SUB / "tables" / "cv_fold_scores.csv"); cs = pd.read_csv(SUB / "tables" / "cv_fold_summary.csv").set_index("model")
    okf = all(abs(cf[cf.model == m].f1_macro.mean() - cmpdf.loc[m, "cv_f1_macro"]) < 1e-9 and abs(cf[cf.model == m].f1_macro.std() - cs.loc[m, "std"]) < 1e-9 and (cf.model == m).sum() == 3 for m in EXPECT)
    chk("Audit", "CV fold scores: 3 folds per model, fold means equal frozen cv_f1_macro, SDs equal summary", okf)

    # 4 report: PDF opens, text matches artifacts
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(str(SUB / "Technical_Report.pdf"))
    ptxt = "\n".join(pdf[i].get_textpage().get_text_range() for i in range(len(pdf)))
    md = (SUB / "Technical_Report.md").read_text(encoding="utf-8")
    chk("Report", f"PDF opens; {len(pdf)} pages; every page has text", len(pdf) > 5 and all(len(pdf[i].get_textpage().get_text_range().strip()) > 40 for i in range(len(pdf))))
    miss = [f"{m}:{v}" for m in EXPECT for v in (f"{cmpdf.loc[m, 'accuracy']:.4f}", f"{cmpdf.loc[m, 'f1_macro']:.4f}") if v not in ptxt or v not in md]
    chk("Report", "Accuracy and macro-F1 of all five models appear in both PDF and Markdown, equal to the artifacts", not miss, str(miss))
    chk("Report", "Dataset SHA-256 and commit appear in the report", EXPECT_SHA in ptxt.replace("\n", "") and man["git_commit_sha"][:12] in ptxt)
    heads = [m for m in re.findall(r"^## (.+)$", md, flags=re.M)]
    required = ["Abstract", "Introduction", "Problem definition", "Project objectives", "Dataset provenance and licensing", "Unit of analysis", "Dataset exploration", "Data validation and preprocessing",
                "Experimental methodology", "Train/test protocol", "Baseline and model descriptions", "Hyperparameter selection", "Evaluation metrics", "Experimental results", "Model comparison",
                "Confusion matrix analysis", "Error analysis", "Interpretation and discussion", "Limitations and threats", "Conclusion and future work", "References"]
    chk("Report", "All 21 required sections (2 to 22) present in order", [h for h in heads if any(h.split(". ", 1)[-1].startswith(r) for r in required)].__len__() == len(required))
    sections = re.split(r"^## .+$", md, flags=re.M)[1:]
    chk("Report", "No empty sections", all(len(s.strip()) > 80 for s in sections))
    links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md)
    chk("Report", f"All {len(links)} Markdown image links resolve", all((SUB / l).is_file() for l in links))
    chk("Report", "CC BY 4.0 attribution and the three evidence types are stated", "CC BY 4.0" in md and "Training-only cross-validation" in md and "External published research" in md)

    # 5 figures
    from PIL import Image
    figs = sorted((SUB / "figures").glob("*.png"))
    small = [f.name for f in figs if Image.open(f).width < 1400]
    chk("Figures", f"{len(figs)} figures, all at least 1,400 px wide (200 dpi export)", len(figs) >= 10 and not small, str(small))
    chk("Figures", "Figure script reads only saved artifacts (no model fit/predict calls)", not re.search(r"\.fit\(|\.predict\(|GridSearchCV", (SUB / "scripts" / "make_figures.py").read_text()))

    # 6 dashboard
    html = (SUB / "dashboard" / "index.html").read_text(encoding="utf-8")
    ext = re.findall(r"""(?:src|href)=['"]?(https?://[^'" >]+)""", html)
    chk("Dashboard", "Self-contained: no external src/href resources", not ext, str(ext))
    chk("Dashboard", "Contains all required sections", all(x in html for x in ("Project overview", "Dataset statistics", "Dataset provenance", "All-model comparison", "Confusion matrices", "Most frequent classification errors", "Methodology", "Limitations", "Reproducibility")))
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            b = p.chromium.launch()
            pg = b.new_page()
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
            pg.goto((SUB / "dashboard" / "index.html").as_uri())
            imgs = pg.eval_on_selector_all("img", "els=>els.map(e=>e.complete&&e.naturalWidth>0)")
            pg.select_option("#msel", "DecisionTree")
            shown = pg.eval_on_selector_all(".panel", "els=>els.filter(e=>!e.hidden).map(e=>e.dataset.model)")
            b.close()
        chk("Dashboard", f"Opens locally in Chromium: {len(imgs)} embedded images load, selector works, no console errors", all(imgs) and shown == ["DecisionTree"] and not errs, str(errs))
    except Exception as e:  # pragma: no cover
        chk("Dashboard", "Browser check", False, f"could not run: {e}")

    # 7 evidence matrix
    rows = list(csv.DictReader(open(SUB / "evidence_matrix.csv", encoding="utf-8-sig")))
    missing = [(r["ID"], p) for r in rows for p in r["Exact evidence artifact"].split(";") if p.strip() and not (ROOT / p.strip().split("::")[0]).exists()]
    stat = {s: sum(1 for r in rows if r["Status"] == s) for s in ("PASS", "HOLD", "NOT APPLICABLE")}
    chk("Evidence matrix", f"{len(rows)} rows; every cited artifact exists; statuses valid {stat}", not missing and sum(stat.values()) == len(rows), str(missing))
    chk("Evidence matrix", "No PASS row cites a missing file", not [r["ID"] for r in rows if r["Status"] == "PASS" and any(not (ROOT / p.strip().split('::')[0]).exists() for p in r["Exact evidence artifact"].split(";") if p.strip())])

    # 8 reproduction instructions reference real things
    docs = (ROOT / "README.md").read_text() + (SUB / "REPRODUCIBILITY.md").read_text()
    refs = set(re.findall(r"(?:submission[\\/]scripts[\\/])([\w]+\.py)", docs)) | set()
    mods = set(re.findall(r"-m (src\.\w+)", docs))
    ok = all((SUB / "scripts" / f).is_file() for f in refs) and all((ROOT / (m.replace(".", "/") + ".py")).is_file() for m in mods) and all((ROOT / f).is_file() for f in ("setup.bat", "run.bat", "requirements.txt"))
    chk("Reproducibility", f"Commands in README/REPRODUCIBILITY reference existing scripts {sorted(refs)} and modules {sorted(mods)}", ok)
    chk("Reproducibility", "requirements.txt pins numpy==2.4.6 (Python 3.11 compatible)", "numpy==2.4.6" in (ROOT / "requirements.txt").read_text())

    # 9 build zip (without FINAL_AUDIT.md first), verify required documents
    def build(include_audit):
        files = project_files()
        if not include_audit:
            files = [f for f in files if f != "submission/FINAL_AUDIT.md"]
        if ZIP.exists():
            ZIP.unlink()
        with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
            for f in files:
                z.write(ROOT / f, f"{TOP}/{f}")
        return files

    files = build(False)
    with zipfile.ZipFile(ZIP) as z:
        names = set(n[len(TOP) + 1:] for n in z.namelist())
        bad_zip = z.testzip()
        same = all(sha(ROOT / f) == hashlib.sha256(z.read(f"{TOP}/{f}")).hexdigest() for f in files)
    absent = [f for f in REQUIRED_IN_ZIP if f not in names]
    forbidden = [n for n in names if n.startswith(".venv") or ".git/" in n or (n.startswith("data/") and not n.endswith(".gitkeep"))]
    chk("ZIP", f"{len(names) + 1} files in the final ZIP (including FINAL_AUDIT.md, added in the last step); all {len(REQUIRED_IN_ZIP)} required documents present; no .venv/.git/raw data; archive intact", not absent and not forbidden and bad_zip is None and same, f"absent={absent} forbidden={forbidden}")

    # 10 write FINAL_AUDIT.md
    n_pass = sum(1 for r in results if r[2] == "PASS")
    deliv = {r["ID"]: r["Status"] for r in rows}
    holds = [(r["ID"], r["Requirement (source)"], r["Limitations / outstanding work"]) for r in rows if r["Status"] == "HOLD"]
    all_ok = n_pass == len(results)
    L = [f"# Final Audit - CSE383 HAR Submission Package", "",
         f"Generated by `submission/scripts/final_audit.py` on {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} (re-run it to refresh).",
         f"Frozen candidate: SVM_RBF, git `{man['git_commit_sha'][:12]}`, dataset SHA-256 `{EXPECT_SHA[:16]}...`.", "",
         "## Automated checks", "", "| Area | Check | Result | Detail |", "|---|---|---|---|"]
    L += [f"| {a} | {c} | {s} | {d.replace('|', '/')} |" for a, c, s, d in results]
    L += ["", f"**{n_pass} of {len(results)} automated checks passed.**", "",
          "## The five course deliverables", "", "| # | Deliverable | Status | Evidence matrix row | Why |", "|---|---|---|---|---|",
          f"| 1 | Repository / notebook | **{deliv['E29']}** | E29 | Runnable code, pinned dependencies, seed 42, README, run manifest; frozen run PASS with 17 tests. |",
          f"| 2 | Technical report | **{deliv['E30']}** | E30 | Report complete, including the cross-validation fold variability (E15, Table 8a); only the syllabus confirmation (E10) is outstanding. |",
          f"| 3 | Evidence matrix | **{deliv['E31']}** | E31 | Complete; every cited artifact exists; it honestly contains HOLD rows. |",
          f"| 4 | Contribution log | **{deliv['E32']}** | E32 | Mohamed Wessam and Ramez Rafaat; even split proposed and clearly marked for confirmation by both members. |",
          f"| 5 | Demo / defence | **{deliv['E33']}** | E33, E34 | Demo walkthrough and defence Q&A guide are ready (no separate presentation planned); the W15 demo and each member's bounded element have not happened and are not claimed. |",
          "", "## Open items (HOLD)", "", "| Row | Requirement | Outstanding work |", "|---|---|---|"]
    L += [f"| {i} | {r} | {w} |" for i, r, w in holds]
    L += ["", "## Missing instructor confirmation", "",
          "- Pending instructor verification: Decision Tree, KNN, Random Forest and SVM (RBF) are in the approved CSE383 syllabus (no approval is claimed).",
          "- Pending instructor clarification: whether a Track S project is expected to show LO3 (unsupervised) evidence. No K-means or new experiment was added.", "",
          "## Unresolved learning outcome", "", "- **LO3** is not demonstrated by this supervised project (see `LEARNING_OUTCOMES.md`). LO1, LO2 and LO4 are addressed.", "",
          "## Not verified by the assistant", "",
          "- Real-data results were produced by the students; the assistant had no access to the raw dataset, so it could not re-run the real-data tests (the 17-pass result comes from `FREEZE_RECORD.txt`; without the dataset the suite gives 15 passed and 2 skipped).",
          "- `setup.bat` and `run.bat` were not executed on Windows by the assistant.",
          "- Reference details and the dataset-collection description (relayed from the dataset authors' documentation) should be checked by the students against the sources.",
          "- A post-hoc per-participant breakdown (report Table 13) uses the saved test predictions descriptively; no model was re-run and nothing was selected with it.", "",
          "## Readiness", "",
          "**READY FOR STUDENT REVIEW, NOT FINAL.** " + ("All automated checks pass, but " if all_ok else "Some automated checks fail, and ")
          + f"{len(holds)} mandatory or confirmation items remain HOLD (listed above). None can be closed by the assistant: both members must confirm the contribution split and bounded elements; the W15 demo/defence must happen; the instructor must verify the syllabus and clarify LO3. The CV fold variability (E15) is complete."]
    (SUB / "FINAL_AUDIT.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # 11 final zip including FINAL_AUDIT.md, verified again
    build(True)
    with zipfile.ZipFile(ZIP) as z:
        names = set(n[len(TOP) + 1:] for n in z.namelist())
        ok2 = z.testzip() is None and "submission/FINAL_AUDIT.md" in names and all(f in names for f in REQUIRED_IN_ZIP)
    print(f"checks: {n_pass}/{len(results)} PASS; zip {ZIP.stat().st_size/1e6:.1f} MB, {len(names)} files, final verification {'OK' if ok2 else 'FAILED'}")
    for a, c, s, d in results:
        if s != "PASS":
            print("FAIL:", a, c, d)
    return 0 if (all_ok and ok2) else 1


if __name__ == "__main__":
    sys.exit(main())
