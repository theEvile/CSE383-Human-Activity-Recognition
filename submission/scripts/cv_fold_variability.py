"""Training-only fold-level cross-validation scores (variability evidence).

Why: the frozen artifacts store only the MEAN CV macro-F1 per model. This script recomputes the three
per-fold scores using exactly the frozen protocol and the frozen best parameters, so the fold spread can be reported.

Safety properties
- Reads ONLY train/X_train.txt, train/y_train.txt, train/subject_train.txt. Test files are never opened.
- Does not tune: it uses best_params from outputs/run_manifest.json as they are.
- Does not write to outputs/, models/ or reports/. Writes only submission/tables/ and submission/figures/.
- Verifies that the mean of its fold scores equals the frozen cv_f1_macro (tolerance 1e-9). A mismatch is reported
  and the script exits with code 2 (the CSV is still written but flagged, so the discrepancy is visible, not hidden).

Run from the project root (after setup.bat):
    .venv\\Scripts\\python.exe submission\\scripts\\cv_fold_variability.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data_loader import _matrix, _vector, default_dataset_dir  # noqa: E402
from src.train import CV_FOLDS, SEED, model_specs  # noqa: E402

TOL = 1e-9


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", default=None)
    ap.add_argument("--manifest", default=str(ROOT / "outputs" / "run_manifest.json"))
    ap.add_argument("--skip-verify", action="store_true", help="testing only (synthetic data)")
    ap.add_argument("--out-dir", default=str(ROOT / "submission"))
    args = ap.parse_args(argv)

    d = Path(args.dataset_dir) if args.dataset_dir else default_dataset_dir(ROOT)
    X = _matrix(d / "train" / "X_train.txt")
    y = _vector(d / "train" / "y_train.txt")
    groups = _vector(d / "train" / "subject_train.txt")
    manifest = json.loads(Path(args.manifest).read_text())
    seed = manifest["seeds"]["global"] if "seeds" in manifest else SEED
    folds = list(GroupKFold(n_splits=CV_FOLDS).split(X, y, groups))

    rows, mismatches = [], []
    for name, (pipe, _grid) in model_specs(seed=seed, fast=bool(manifest.get("fast_mode", False))).items():
        info = manifest["models"][name]
        est = clone(pipe).set_params(**info["best_params"])
        scores = []
        for k, (tr, va) in enumerate(folds):
            m = clone(est).fit(X[tr], y[tr])
            s = float(f1_score(y[va], m.predict(X[va]), average="macro"))
            scores.append(s)
            rows.append({"model": name, "fold": k + 1, "n_train_windows": len(tr), "n_val_windows": len(va),
                         "n_val_subjects": len(set(groups[va])), "f1_macro": s})
        mean, frozen = float(np.mean(scores)), float(info["cv_f1_macro"])
        ok = abs(mean - frozen) <= TOL
        if not ok:
            mismatches.append((name, mean, frozen))
        print(f"{name:13s} folds={[round(s, 4) for s in scores]} mean={mean:.6f} frozen={frozen:.6f} "
              f"{'MATCH' if ok else 'MISMATCH'}")

    df = pd.DataFrame(rows)
    summ = df.groupby("model")["f1_macro"].agg(["mean", "std", "min", "max"]).reset_index()
    summ["std_note"] = "sample std (ddof=1) over 3 folds; indicative only"
    out = Path(args.out_dir)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "tables" / "cv_fold_scores.csv", index=False)
    summ.to_csv(out / "tables" / "cv_fold_summary.csv", index=False)
    print("wrote", out / "tables" / "cv_fold_scores.csv", "and cv_fold_summary.csv")

    if mismatches and not args.skip_verify:
        print("CV VERIFICATION FAILED (fold means differ from the frozen cv_f1_macro):")
        for n, a, b in mismatches:
            print(f"  {n}: recomputed {a:.9f} vs frozen {b:.9f}")
        return 2
    print("CV VERIFICATION PASS" if not args.skip_verify else "verification skipped (test mode)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
