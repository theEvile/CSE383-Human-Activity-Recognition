"""Load the UCI HAR dataset exactly as distributed (never modified or repaired)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIRNAME = "UCI HAR Dataset"

ACTIVITY_LABELS = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING",
}
CLASS_IDS = list(ACTIVITY_LABELS)
CLASS_NAMES = [ACTIVITY_LABELS[i] for i in CLASS_IDS]
NAME_TO_ID = {v: k for k, v in ACTIVITY_LABELS.items()}

REQUIRED_FILES = [
    "train/X_train.txt",
    "train/y_train.txt",
    "train/subject_train.txt",
    "test/X_test.txt",
    "test/y_test.txt",
    "test/subject_test.txt",
    "features.txt",
    "activity_labels.txt",
    "README.txt",
]


def default_dataset_dir(root: Path = PROJECT_ROOT) -> Path:
    return Path(root) / "data" / "raw" / DATASET_DIRNAME


@dataclass
class HARData:
    X_train: np.ndarray
    y_train: np.ndarray
    subj_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    subj_test: np.ndarray
    feature_names: list
    activity_labels: dict


def _matrix(path: Path) -> np.ndarray:
    return pd.read_csv(path, sep=r"\s+", header=None, dtype=float).to_numpy()


def _vector(path: Path) -> np.ndarray:
    return np.loadtxt(path, dtype=int).reshape(-1)


def read_feature_names(path: Path) -> list:
    names = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            names.append(line.split(None, 1)[1].strip())
    return names


def read_activity_labels(path: Path) -> dict:
    out = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            idx, name = line.split(None, 1)
            out[int(idx)] = name.strip()
    return out


def load_dataset(dataset_dir: Path) -> HARData:
    d = Path(dataset_dir)
    return HARData(
        X_train=_matrix(d / "train" / "X_train.txt"),
        y_train=_vector(d / "train" / "y_train.txt"),
        subj_train=_vector(d / "train" / "subject_train.txt"),
        X_test=_matrix(d / "test" / "X_test.txt"),
        y_test=_vector(d / "test" / "y_test.txt"),
        subj_test=_vector(d / "test" / "subject_test.txt"),
        feature_names=read_feature_names(d / "features.txt"),
        activity_labels=read_activity_labels(d / "activity_labels.txt"),
    )
