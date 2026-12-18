import shutil

import numpy as np
import pytest

from src.data_loader import ACTIVITY_LABELS, CLASS_NAMES, default_dataset_dir, read_activity_labels
from src.validation import OFFICIAL_DIMS, ValidationError, validate_dataset

from .conftest import SYN_DIMS

REAL = default_dataset_dir()
needs_real = pytest.mark.skipif(not (REAL / "features.txt").is_file(), reason="official dataset not extracted")


def test_class_mapping_constant():
    assert ACTIVITY_LABELS == {1: "WALKING", 2: "WALKING_UPSTAIRS", 3: "WALKING_DOWNSTAIRS",
                               4: "SITTING", 5: "STANDING", 6: "LAYING"}
    assert CLASS_NAMES == list(ACTIVITY_LABELS.values())


@needs_real
def test_real_dataset_valid_and_dimensions():
    data, report = validate_dataset(REAL, **OFFICIAL_DIMS)
    assert data.X_train.shape == (7352, 561)
    assert data.X_test.shape == (2947, 561)
    assert report["status"] == "PASS" and len(report["sha256"]) == 64


@needs_real
def test_real_class_mapping_and_subject_separation():
    data, _ = validate_dataset(REAL, **OFFICIAL_DIMS)
    assert read_activity_labels(REAL / "activity_labels.txt") == ACTIVITY_LABELS
    assert not set(data.subj_train) & set(data.subj_test)
    assert np.isfinite(data.X_train).all() and np.isfinite(data.X_test).all()


def test_synthetic_passes_validation(synthetic_dataset):
    _, report = validate_dataset(synthetic_dataset, **SYN_DIMS)
    assert report["dimensions"]["train_rows"] == 300


def test_wrong_dimensions_fail(synthetic_dataset):
    with pytest.raises(ValidationError) as e:
        validate_dataset(synthetic_dataset, **OFFICIAL_DIMS)
    assert "expected 7352" in str(e.value)


def test_missing_file_fails(tmp_path, synthetic_dataset):
    d = tmp_path / "UCI HAR Dataset"
    shutil.copytree(synthetic_dataset, d)
    (d / "train" / "y_train.txt").unlink()
    with pytest.raises(ValidationError, match="y_train.txt"):
        validate_dataset(d, **SYN_DIMS)


def test_subject_overlap_fails(tmp_path, synthetic_dataset):
    d = tmp_path / "UCI HAR Dataset"
    shutil.copytree(synthetic_dataset, d)
    s = np.loadtxt(d / "test" / "subject_test.txt", dtype=int)
    s[0] = 1  # subject 1 belongs to train
    np.savetxt(d / "test" / "subject_test.txt", s, fmt="%d")
    with pytest.raises(ValidationError, match="both train and test"):
        validate_dataset(d, **SYN_DIMS)


def test_nan_fails(tmp_path, synthetic_dataset):
    d = tmp_path / "UCI HAR Dataset"
    shutil.copytree(synthetic_dataset, d)
    X = np.loadtxt(d / "train" / "X_train.txt")
    X[0, 0] = np.nan
    np.savetxt(d / "train" / "X_train.txt", X, fmt="%.8e")
    with pytest.raises(ValidationError, match="NaN"):
        validate_dataset(d, **SYN_DIMS)
