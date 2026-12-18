"""All plots (matplotlib only). Figures are saved under reports/figures/."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .data_loader import CLASS_NAMES  # noqa: E402


def _save(fig, path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return Path(path)


def _draw_cm(ax, cm, title):
    n = len(CLASS_NAMES)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(n))
    ax.set_yticklabels(CLASS_NAMES, fontsize=7)
    thresh = cm.max() / 2 if cm.max() else 0
    for i in range(n):
        for j in range(n):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > thresh else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=9)
    return im


def plot_confusion_matrix(cm, title, path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = _draw_cm(ax, cm, title)
    fig.colorbar(im, ax=ax)
    return _save(fig, path)


def plot_all_confusion_matrices(cms: dict, path) -> Path:
    n = len(cms)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5.5 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (name, cm) in zip(axes, cms.items()):
        _draw_cm(ax, cm, name)
    for ax in axes[n:]:
        ax.axis("off")
    return _save(fig, path)


def plot_model_comparison(df, path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(df))
    w = 0.27
    for k, (col, label) in enumerate([("accuracy", "Accuracy"), ("f1_macro", "F1 macro"), ("f1_weighted", "F1 weighted")]):
        ax.bar(x + (k - 1) * w, df[col], w, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(df["model"], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (test set)")
    ax.set_title("Model comparison (measured on held-out test set)")
    ax.legend()
    return _save(fig, path)


def plot_per_class_f1(reports: dict, path) -> Path:
    fig, ax = plt.subplots(figsize=(11, 5))
    names = list(reports)
    w = 0.8 / len(names)
    x = np.arange(len(CLASS_NAMES))
    for k, name in enumerate(names):
        vals = [reports[name][c]["f1-score"] for c in CLASS_NAMES]
        ax.bar(x + (k - (len(names) - 1) / 2) * w, vals, w, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1-score (test set)")
    ax.set_title("Per-class F1 by model")
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_feature_importance(importances, feature_names, title, path, top=20) -> Path:
    idx = np.argsort(importances)[::-1][:top][::-1]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh([feature_names[i] for i in idx], np.asarray(importances)[idx])
    ax.tick_params(axis="y", labelsize=7)
    ax.set_xlabel("Importance")
    ax.set_title(title)
    return _save(fig, path)


def plot_error_analysis(pairs, title, path, top=10) -> Path:
    df = pairs.head(top)
    fig, ax = plt.subplots(figsize=(9, 5))
    if len(df):
        labels = [f"{t} -> {p}" for t, p in zip(df["true_activity"], df["predicted_as"])][::-1]
        ax.barh(labels, df["count"].tolist()[::-1])
        ax.set_xlabel("Misclassified test samples")
    else:
        ax.text(0.5, 0.5, "No misclassifications", ha="center", va="center")
        ax.axis("off")
    ax.set_title(title)
    return _save(fig, path)
