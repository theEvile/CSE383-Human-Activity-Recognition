"""Dataset validation. Fails loudly; never repairs or replaces source data."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .data_loader import (
    ACTIVITY_LABELS,
    CLASS_IDS,
    PROJECT_ROOT,
    REQUIRED_FILES,
    default_dataset_dir,
    load_dataset,
)
from .metadata import DATASET_SOURCE, sha256_dataset, utc_now, write_json

OFFICIAL_DIMS = dict(expected_train=7352, expected_test=2947, expected_features=561, expected_subjects=30)


class ValidationError(Exception):
    def __init__(self, issues):
        self.issues = list(issues)
        super().__init__("Dataset validation failed:\n- " + "\n- ".join(self.issues))


def validate_dataset(
    dataset_dir,
    expected_train=7352,
    expected_test=2947,
    expected_features=561,
    expected_subjects=30,
):
    """Return (HARData, report). Raise ValidationError listing every issue found."""
    d = Path(dataset_dir)
    missing = [f for f in REQUIRED_FILES if not (d / f).is_file()]
    if missing:
        raise ValidationError([f"Missing required file: {m} (looked in {d})" for m in missing])

    try:
        data = load_dataset(d)
    except Exception as exc:  # parsing problems are validation failures, not repaired
        raise ValidationError([f"Could not parse dataset files: {type(exc).__name__}: {exc}"])

    issues = []

    # dimensions
    if data.X_train.shape[1] != expected_features:
        issues.append(f"X_train has {data.X_train.shape[1]} feature columns, expected {expected_features}")
    if data.X_test.shape[1] != expected_features:
        issues.append(f"X_test has {data.X_test.shape[1]} feature columns, expected {expected_features}")
    if len(data.feature_names) != expected_features:
        issues.append(f"features.txt lists {len(data.feature_names)} names, expected {expected_features}")
    if data.X_train.shape[0] != expected_train:
        issues.append(f"Train has {data.X_train.shape[0]} rows, expected {expected_train}")
    if data.X_test.shape[0] != expected_test:
        issues.append(f"Test has {data.X_test.shape[0]} rows, expected {expected_test}")
    if not (len(data.y_train) == len(data.subj_train) == data.X_train.shape[0]):
        issues.append("Train X/y/subject row counts differ")
    if not (len(data.y_test) == len(data.subj_test) == data.X_test.shape[0]):
        issues.append("Test X/y/subject row counts differ")

    # labels
    if data.activity_labels != ACTIVITY_LABELS:
        issues.append(f"activity_labels.txt {data.activity_labels} does not match official mapping {ACTIVITY_LABELS}")
    for split, y in (("train", data.y_train), ("test", data.y_test)):
        bad = sorted(set(np.unique(y).tolist()) - set(CLASS_IDS))
        if bad:
            issues.append(f"{split} labels outside the six official classes: {bad}")

    # finite values
    for split, X in (("train", data.X_train), ("test", data.X_test)):
        n_nan = int(np.isnan(X).sum())
        n_inf = int(np.isinf(X).sum())
        if n_nan or n_inf:
            issues.append(f"{split} features contain {n_nan} NaN and {n_inf} infinite values")

    # subject separation
    tr, te = set(data.subj_train.tolist()), set(data.subj_test.tolist())
    overlap = sorted(tr & te)
    if overlap:
        issues.append(f"Subjects appear in both train and test: {overlap}")
    if expected_subjects is not None and len(tr | te) != expected_subjects:
        issues.append(f"Found {len(tr | te)} distinct subjects, expected {expected_subjects}")

    if issues:
        raise ValidationError(issues)

    report = {
        "status": "PASS",
        "validated_at_utc": utc_now(),
        "dataset_dir": str(d),
        "source": DATASET_SOURCE,
        "sha256": sha256_dataset(d),
        "dimensions": {
            "n_features": int(data.X_train.shape[1]),
            "train_rows": int(data.X_train.shape[0]),
            "test_rows": int(data.X_test.shape[0]),
            "total_rows": int(data.X_train.shape[0] + data.X_test.shape[0]),
        },
        "subjects": {"train": sorted(tr), "test": sorted(te), "overlap": []},
        "class_counts_train": {ACTIVITY_LABELS[k]: int((data.y_train == k).sum()) for k in CLASS_IDS},
        "class_counts_test": {ACTIVITY_LABELS[k]: int((data.y_test == k).sum()) for k in CLASS_IDS},
    }
    return data, report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Validate the UCI HAR dataset.")
    ap.add_argument("--dataset-dir", default=None)
    args = ap.parse_args(argv)
    d = Path(args.dataset_dir) if args.dataset_dir else default_dataset_dir()
    try:
        _, report = validate_dataset(d, **OFFICIAL_DIMS)
    except ValidationError as exc:
        print("VALIDATION FAIL")
        for issue in exc.issues:
            print(f"  - {issue}")
        return 1
    write_json(report, PROJECT_ROOT / "outputs" / "dataset_validation.json")
    print("VALIDATION PASS")
    print(f"  dir    : {d}")
    print(f"  dims   : {report['dimensions']}")
    print(f"  sha256 : {report['sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
