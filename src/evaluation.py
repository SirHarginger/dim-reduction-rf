"""Evaluation and result-saving helpers."""

from __future__ import annotations

import os
from pathlib import Path

_MPLCONFIGDIR = Path(os.environ.get("MPLCONFIGDIR", "/tmp/matplotlib-cache"))
_MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(_MPLCONFIGDIR)
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_curve,
)


METRIC_COLUMNS = ("accuracy", "precision", "recall", "f1", "mcc")
SUMMARY_COLUMNS = (
    "method",
    "accuracy_mean",
    "accuracy_std",
    "precision_mean",
    "precision_std",
    "recall_mean",
    "recall_std",
    "f1_mean",
    "f1_std",
    "mcc_mean",
    "mcc_std",
)
COMPONENT_SELECTION_COLUMNS = (
    "method",
    "fold",
    "retention_strategy",
    "selected_components",
    "candidate_components",
    "validation_scores_by_candidate",
    "selection_metric",
    "selection_score",
    "status",
    "notes",
    "sklearn_estimator",
    "fit_uses_labels",
    "selection_uses_labels",
    "variance_or_eigenvalue_threshold",
    "cumulative_value_reached",
    "explained_variance_ratio",
    "cumulative_explained_variance",
    "kernel_eigenvalues",
    "cumulative_kernel_eigenvalue_energy",
    "number_of_classes",
    "lda_component_limit",
    "inner_cv_splits",
    "inner_cv_metric",
    "best_inner_cv_score",
    "max_iter",
    "tol",
    "polynomial_degree",
    "expanded_feature_count",
    "kpca_mode",
    "kernel",
    "approximation",
    "nystroem_components",
    "incremental_pca_batch_size",
    "max_output_components",
    "resource_message",
)


def compute_metrics(
    y_true,
    y_pred,
    *,
    average: str = "binary",
    pos_label: int = 1,
) -> dict[str, float]:
    """Compute the fixed classification metrics for one fold."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=average, pos_label=pos_label, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=average, pos_label=pos_label, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=average, pos_label=pos_label, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }


def fold_confusion_matrix(y_true, y_pred, *, labels: list[int]) -> np.ndarray:
    """Return a confusion matrix with a stable label order."""
    return confusion_matrix(y_true, y_pred, labels=labels)


def summarize_results(per_fold_results: pd.DataFrame) -> pd.DataFrame:
    """Summarize mean and standard deviation metrics by DR method."""
    rows = []
    for method, group in per_fold_results.groupby("method", sort=False):
        row = {"method": method}
        for metric in METRIC_COLUMNS:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_std"] = group[metric].std(ddof=1) if len(group) > 1 else 0.0
        rows.append(row)

    return pd.DataFrame(rows)


def save_metrics(
    per_fold_results: pd.DataFrame,
    summary_results: pd.DataFrame,
    metrics_dir: str | Path,
) -> tuple[Path, Path]:
    """Save per-fold and summary metric tables."""
    output_dir = Path(metrics_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    per_fold_path = output_dir / "per_fold_results.csv"
    summary_path = output_dir / "summary_results.csv"
    per_fold_results.to_csv(per_fold_path, index=False)
    summary_results.to_csv(summary_path, index=False)
    return per_fold_path, summary_path


def save_method_metrics(
    per_fold_results: pd.DataFrame,
    summary_results: pd.DataFrame,
    metrics_dir: str | Path,
    *,
    method: str,
) -> tuple[Path, Path]:
    """Save method-specific per-fold and summary metric tables."""
    output_dir = Path(metrics_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    per_fold_path = output_dir / f"{method}_per_fold_results.csv"
    summary_path = output_dir / f"{method}_summary_results.csv"
    per_fold_results.to_csv(per_fold_path, index=False)
    summary_results.to_csv(summary_path, index=False)
    return per_fold_path, summary_path


def update_global_summary(
    summary_results: pd.DataFrame,
    metrics_dir: str | Path,
) -> Path:
    """Merge method summaries into the global summary file without duplicates."""
    output_dir = Path(metrics_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary_results.csv"

    if summary_path.exists() and summary_path.stat().st_size > 0:
        existing = pd.read_csv(summary_path)
    else:
        existing = pd.DataFrame(columns=SUMMARY_COLUMNS)

    methods = set(summary_results["method"])
    existing = existing[~existing["method"].isin(methods)]
    combined = pd.concat([existing, summary_results], ignore_index=True)

    for column in SUMMARY_COLUMNS:
        if column not in combined.columns:
            combined[column] = pd.NA
    combined = combined.loc[:, SUMMARY_COLUMNS]

    temp_path = summary_path.with_name(f"{summary_path.name}.tmp")
    combined.to_csv(temp_path, index=False)
    temp_path.replace(summary_path)
    return summary_path


def update_component_selection(
    records: list[dict],
    metrics_dir: str | Path,
    *,
    method: str,
) -> Path:
    """Save component-retention decisions, replacing rows for a rerun method."""
    output_dir = Path(metrics_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "component_selection.csv"

    if output_path.exists() and output_path.stat().st_size > 0:
        existing = pd.read_csv(output_path)
    else:
        existing = pd.DataFrame(columns=COMPONENT_SELECTION_COLUMNS)

    existing = existing[existing["method"] != method]
    new_records = pd.DataFrame(records)
    combined = pd.concat([existing, new_records], ignore_index=True)

    for column in COMPONENT_SELECTION_COLUMNS:
        if column not in combined.columns:
            combined[column] = pd.NA
    combined = combined.loc[:, COMPONENT_SELECTION_COLUMNS]

    temp_path = output_path.with_name(f"{output_path.name}.tmp")
    combined.to_csv(temp_path, index=False)
    temp_path.replace(output_path)
    return output_path


def save_confusion_matrix_plot(
    matrix: np.ndarray,
    *,
    labels: list[int],
    method: str,
    output_dir: str | Path,
) -> Path:
    """Save one aggregated confusion-matrix plot for a method."""
    output_path = Path(output_dir) / "confusion_matrices" / f"{method}_confusion_matrix.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title(f"{method}-RF Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(len(labels)), labels=labels)
    ax.set_yticks(range(len(labels)), labels=labels)

    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = int(matrix[row, column])
            color = "white" if value > threshold else "black"
            ax.text(column, row, f"{value:,}", ha="center", va="center", color=color)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_roc_curve_plot(
    y_true,
    y_score,
    *,
    pos_label: int,
    method: str,
    output_dir: str | Path,
) -> Path:
    """Save one out-of-fold ROC curve plot for a binary method run."""
    output_path = Path(output_dir) / "roc_curves" / f"{method}_roc_curve.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if y_true.shape[0] != y_score.shape[0]:
        raise ValueError("ROC y_true and y_score must have the same length.")

    fpr, tpr, _ = roc_curve(y_true, y_score, pos_label=pos_label)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot(fpr, tpr, color="#1f77b4", linewidth=2.0, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], color="#7f7f7f", linewidth=1.2, linestyle="--")

    ax.set_title(f"{method}-RF ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path
