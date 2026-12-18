"""Preprocessing lives inside the Pipeline so it is fit on training folds only."""
from __future__ import annotations

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(estimator) -> Pipeline:
    """Scaler + classifier. The scaler is fit only on whatever data fit() receives."""
    return Pipeline([("scale", StandardScaler()), ("clf", estimator)])


def unique_feature_names(names) -> list:
    """features.txt contains duplicate names; suffix repeats with their column index."""
    seen, out = {}, []
    for i, n in enumerate(names):
        if n in seen:
            out.append(f"{n}__{i}")
        else:
            seen[n] = i
            out.append(n)
    return out
