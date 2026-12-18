import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import ACTIVITY_LABELS  # noqa: E402

SYN_DIMS = dict(expected_train=300, expected_test=120, expected_features=20, expected_subjects=30)


def make_synthetic_dataset(dest, n_train=300, n_test=120, n_features=20, seed=0):
    """Tiny UCI-HAR-shaped dataset for tests only (21 train / 9 test subjects, 6 classes)."""
    rng = np.random.default_rng(seed)
    root = Path(dest) / "UCI HAR Dataset"
    (root / "train").mkdir(parents=True, exist_ok=True)
    (root / "test").mkdir(parents=True, exist_ok=True)
    centers = rng.normal(0, 3, size=(6, n_features))

    def block(n, subjects):
        idx = np.arange(n)
        subj = np.array(subjects)[idx % len(subjects)]
        y = (idx // len(subjects)) % 6 + 1
        X = centers[y - 1] + rng.normal(0, 1, size=(n, n_features))
        return X, y, subj

    for split, n, subs in (("train", n_train, range(1, 22)), ("test", n_test, range(22, 31))):
        X, y, s = block(n, list(subs))
        np.savetxt(root / split / f"X_{split}.txt", X, fmt="%.8e")
        np.savetxt(root / split / f"y_{split}.txt", y, fmt="%d")
        np.savetxt(root / split / f"subject_{split}.txt", s, fmt="%d")
    (root / "features.txt").write_text("\n".join(f"{i+1} feat{i}" for i in range(n_features)) + "\n")
    (root / "activity_labels.txt").write_text("\n".join(f"{k} {v}" for k, v in ACTIVITY_LABELS.items()) + "\n")
    (root / "README.txt").write_text("synthetic test data\n")
    return root


@pytest.fixture(scope="session")
def synthetic_dataset(tmp_path_factory):
    return make_synthetic_dataset(tmp_path_factory.mktemp("syn"))


@pytest.fixture(scope="session")
def pipeline_run(tmp_path_factory, synthetic_dataset):
    from src.train import run_pipeline

    root = tmp_path_factory.mktemp("run1")
    res = run_pipeline(synthetic_dataset, root, fast=True, dims=SYN_DIMS, log=lambda *_: None)
    return {"root": root, "result": res}
