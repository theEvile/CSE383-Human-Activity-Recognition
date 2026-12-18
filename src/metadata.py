"""Dataset provenance, hashing and run-environment metadata."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path

import numpy as np

from .data_loader import REQUIRED_FILES

DATASET_SOURCE = {
    "name": "Human Activity Recognition Using Smartphones",
    "url": "https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones",
    "doi": "10.24432/C54S4K",
    "license": "CC BY 4.0",
    "citation": (
        "Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). "
        "A Public Domain Dataset for Human Activity Recognition Using Smartphones. "
        "21st European Symposium on Artificial Neural Networks (ESANN 2013)."
    ),
    "retrieval": "Manually downloaded by the user from the official UCI ZIP and extracted into data/raw/.",
}

PACKAGES = ["numpy", "pandas", "scikit-learn", "matplotlib", "joblib", "pytest"]


def sha256_dataset(dataset_dir: Path) -> str:
    """Deterministic SHA-256 over all required dataset files (relative path + bytes)."""
    h = hashlib.sha256()
    for rel in sorted(REQUIRED_FILES):
        h.update(rel.encode("utf-8"))
        with open(Path(dataset_dir) / rel, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def git_commit_sha(root: Path):
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(root), capture_output=True, text=True, timeout=10
        )
        sha = out.stdout.strip()
        return sha if out.returncode == 0 and sha else None
    except Exception:
        return None


def dependency_versions() -> dict:
    versions = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def environment_info() -> dict:
    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "dependencies": dependency_versions(),
    }


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def write_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_default)
