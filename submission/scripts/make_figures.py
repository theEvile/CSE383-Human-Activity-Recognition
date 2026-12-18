"""Regenerate report figures from the FROZEN artifacts (read-only).

Reads: outputs/*.json, outputs/*.csv, reports/tables/*.csv
Writes: submission/figures/*.png   (never touches outputs/, models/ or reports/)
No model is trained or evaluated here; every plotted value is read from a saved artifact.
Run from the project root:  python submission/scripts/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "submission" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
# validated categorical slots 1-4 (blue, orange, aqua, yellow) + neutral gray for the baseline
MODEL_COLOR = {"SVM_RBF": "#257de0", "RandomForest": "#f47230", "KNN": "#00b894",
               "DecisionTree": "#f2a600", "Dummy": "#8c8c8c"}
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#a9cdf5", "#257de0", "#0b3d7a"])
DPI = 200

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})

cmp_df = pd.read_csv(ROOT / "outputs" / "model_comparison.csv")
reports = json.loads((ROOT / "outputs" / "classification_reports.json").read_text())
cms = {k: np.array(v["matrix"]) for k, v in json.loads((ROOT / "outputs" / "confusion_matrices.json").read_text()).items()}
valid = json.loads((ROOT / "outputs" / "dataset_validation.json").read_text())
manifest = json.loads((ROOT / "outputs" / "run_manifest.json").read_text())
BEST = manifest["best_model_by_cv"]
N_TEST = int(valid["dimensions"]["test_rows"])
ORDER = list(cmp_df.sort_values("f1_macro", ascending=False)["model"])  # best -> worst (test macro-F1)

for k, cm in cms.items():  # integrity guard: every matrix is 6x6 and sums to the test size
    assert cm.shape == (6, 6) and cm.sum() == N_TEST, k


def save(fig, name):
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def draw_cm(ax, cm, title, fs=8, small=False):
    row = cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(row, cmap=SEQ, vmin=0, vmax=1)
    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.set_xticklabels(CLASSES, rotation=40, ha="right", fontsize=fs)
    ax.set_yticklabels(CLASSES, fontsize=fs)
    for i in range(6):
        for j in range(6):
            c = "white" if row[i, j] > 0.5 else INK
            txt = f"{cm[i, j]}" if small else f"{cm[i, j]}\n{row[i, j]*100:.1f}%"
            ax.text(j, i, txt, ha="center", va="center", color=c, fontsize=fs if small else fs + 0.5)
    ax.set_xlabel("Predicted activity")
    ax.set_ylabel("True activity")
    ax.set_title(title)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def fig01():
    fig, ax = plt.subplots(figsize=(8.2, 7.0))
    im = draw_cm(ax, cms[BEST], f"{BEST} - six-class confusion matrix (official test set, n = {N_TEST:,})", fs=9)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Share of the true class (row-normalised)")
    ax.annotate("Cell text: number of test windows and row percentage. Rows sum to the true-class support.",
                xy=(0.5, -0.33), xycoords="axes fraction", ha="center", fontsize=8.5, color=MUTED)
    save(fig, "fig01_confusion_matrix_best_model.png")


def fig02():
    fig, axes = plt.subplots(2, 3, figsize=(17, 10.5))
    axes = axes.ravel()
    for ax, name in zip(axes, ORDER):
        acc = cmp_df.set_index("model").loc[name, "accuracy"]
        draw_cm(ax, cms[name], f"{name}  (accuracy {acc:.3f})", fs=8, small=True)
    axes[5].axis("off")
    axes[5].text(0, 0.62, "How to read these panels", fontsize=11, fontweight="bold", va="top")
    axes[5].text(0, 0.52, "Numbers: test windows per cell (rows = true activity,\ncolumns = predicted activity).\n"
                 "Colour: share of the true class (row-normalised),\nsame scale in every panel.\n\n"
                 f"Official test set, n = {N_TEST:,}. Models ordered by test macro-F1.",
                 fontsize=9.5, va="top", color=MUTED, linespacing=1.5)
    fig.suptitle("Confusion matrices of all five models (official test set)", fontsize=14, fontweight="bold", y=0.995)
    fig.tight_layout()
    save(fig, "fig02_confusion_matrices_all_models.png")


def bar_metric(metric, ylabel, title, fname):
    d = cmp_df.set_index("model").loc[ORDER]
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    bars = ax.bar(ORDER, d[metric], color=[MODEL_COLOR[m] for m in ORDER], width=0.62, zorder=3)
    for b, v in zip(bars, d[metric]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.4f}", ha="center", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Model (ordered by test macro-F1)")
    ax.set_title(title)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.text(0.99, 0.02, "Dummy = most-frequent-class baseline", transform=ax.transAxes, ha="right", fontsize=8.5, color=MUTED)
    save(fig, fname)


def fig05():
    rep = reports[BEST]
    metrics = [("precision", "Precision", S1), ("recall", "Recall", S2), ("f1-score", "F1-score", S3)]
    x = np.arange(6)
    w = 0.26
    fig, ax = plt.subplots(figsize=(11, 5.4))
    for k, (key, label, col) in enumerate(metrics):
        vals = [rep[c][key] for c in CLASSES]
        bars = ax.bar(x + (k - 1) * w, vals, w, label=label, color=col, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", fontsize=7.2, rotation=90, va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES, rotation=15, ha="right")
    ax.set_ylim(0.6, 1.08)
    ax.set_ylabel("Score (test set); axis starts at 0.6")
    ax.set_xlabel("Activity class")
    ax.set_title(f"{BEST} - precision, recall and F1 per activity (official test set)")
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=False)
    save(fig, "fig05_per_class_precision_recall_f1_best_model.png")


def fig06():
    mat = np.array([[reports[m][c]["f1-score"] for c in CLASSES] for m in ORDER])
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    im = ax.imshow(mat, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(6))
    ax.set_xticklabels(CLASSES, rotation=20, ha="right")
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels(ORDER)
    for i in range(mat.shape[0]):
        for j in range(6):
            ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", color="white" if mat[i, j] > 0.5 else INK, fontsize=9)
    ax.set_xlabel("Activity class")
    ax.set_ylabel("Model")
    ax.set_title("Per-class F1-score by model (official test set)")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("F1-score")
    save(fig, "fig06_per_class_f1_by_model.png")


def fig07():
    tr = [valid["class_counts_train"][c] for c in CLASSES]
    te = [valid["class_counts_test"][c] for c in CLASSES]
    assert sum(tr) == valid["dimensions"]["train_rows"] and sum(te) == N_TEST
    x = np.arange(6)
    w = 0.38
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    for off, vals, lab, col in ((-w / 2, tr, f"Train (n = {sum(tr):,})", S1), (w / 2, te, f"Test (n = {sum(te):,})", S2)):
        bars = ax.bar(x + off, vals, w, label=lab, color=col, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 15, f"{v:,}", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES, rotation=15, ha="right")
    ax.set_ylabel("Number of 2.56 s windows")
    ax.set_xlabel("Activity class")
    ax.set_title("Class distribution in the official train and test splits")
    ax.set_ylim(0, max(tr) * 1.12)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "fig07_class_distribution.png")


def fig08():
    df = pd.read_csv(ROOT / "reports" / "tables" / "error_analysis_best_model.csv").head(10)
    assert int(df["count"].sum()) <= N_TEST
    labels = [f"{t}  →  {p}" for t, p in zip(df["true_activity"], df["predicted_as"])][::-1]
    counts = df["count"].tolist()[::-1]
    pct = df["pct_of_true_class"].tolist()[::-1]
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    bars = ax.barh(labels, counts, color=S1, height=0.62, zorder=3)
    for b, c, p in zip(bars, counts, pct):
        ax.text(c + 0.8, b.get_y() + b.get_height() / 2, f"{c}  ({p:.1f}% of true class)", va="center", fontsize=9)
    ax.set_xlim(0, max(counts) * 1.38)
    ax.set_xlabel("Misclassified test windows (count)")
    ax.set_ylabel("True activity  →  predicted as")
    ax.set_title(f"{BEST} - ten most frequent classification errors (official test set)")
    ax.xaxis.grid(True, color=GRID, zorder=0)
    save(fig, "fig08_most_frequent_errors_best_model.png")


def fig09():
    d = cmp_df.set_index("model").loc[ORDER]
    x = np.arange(len(ORDER))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    for off, col, vals, lab in ((-w / 2, S1, d["cv_f1_macro"], "Training-only CV macro-F1 (mean of 3 subject-grouped folds)"),
                                (w / 2, S2, d["f1_macro"], "Held-out test macro-F1")):
        bars = ax.bar(x + off, vals, w, color=col, label=lab, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=8.8)
    ax.set_xticks(x)
    ax.set_xticklabels(ORDER)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Macro-F1")
    ax.set_xlabel("Model (ordered by test macro-F1)")
    ax.set_title("Cross-validation (training data) versus final held-out test macro-F1")
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.annotate("Bars show CV means; per-fold scores and SD are in Table 8a (report, Section 13).",
                xy=(0.5, -0.19), xycoords="axes fraction", ha="center", fontsize=8.5, color=MUTED)
    save(fig, "fig09_cv_versus_test_macro_f1.png")


def fig10():
    df = pd.read_csv(ROOT / "reports" / "tables" / "feature_importance_RandomForest.csv").head(20)[::-1]
    fig, ax = plt.subplots(figsize=(9.6, 7.0))
    ax.barh(df["feature"], df["importance"], color=S1, height=0.66, zorder=3)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_xlabel("Mean decrease in impurity (RandomForest, fitted on the training set)")
    ax.set_ylabel("Feature (UCI HAR feature name)")
    ax.set_title("RandomForest - twenty largest impurity-based feature importances (exploratory)")
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.annotate("Descriptive only: impurity importances are model-specific, are not causal, and do not explain the selected SVM_RBF model.",
                xy=(0.4, -0.115), xycoords="axes fraction", ha="center", fontsize=8.5, color=MUTED)
    save(fig, "fig10_randomforest_feature_importance_exploratory.png")


if __name__ == "__main__":
    fig01()
    fig02()
    bar_metric("accuracy", "Test accuracy", "Model accuracy comparison (official test set)", "fig03_accuracy_comparison.png")
    bar_metric("f1_macro", "Test macro-F1 (unweighted mean of six per-class F1)", "Model macro-F1 comparison (official test set)", "fig04_macro_f1_comparison.png")
    fig05()
    fig06()
    fig07()
    fig08()
    fig09()
    fig10()
