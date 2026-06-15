"""Leakage-safe cross-validation pipeline for DR-RF experiments."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.component_retention import fit_reducer, resource_limited_record
from src.dimensionality_reduction import (
    ResourceLimitError,
    normalize_method_name,
)
from src.evaluation import (
    compute_metrics,
    fold_confusion_matrix,
    save_confusion_matrix_plot,
    save_method_metrics,
    save_roc_curve_plot,
    summarize_results,
    update_component_selection,
    update_global_summary,
)
from src.models import build_random_forest
from src.preprocessing import build_preprocessor


def load_config(config_path: str | Path = "config.yaml") -> dict:
    """Load the YAML experiment configuration."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    if not isinstance(config, dict):
        raise ValueError(f"Config file is empty or invalid: {path}")
    return config


def maybe_stratified_sample(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    max_samples: int | None,
    random_state: int,
) -> tuple[pd.DataFrame, pd.Series, bool]:
    """Optionally take one reproducible stratified sample before CV."""
    if max_samples is None or max_samples >= len(y):
        return X.copy(), y.copy(), False

    if max_samples < 2:
        raise ValueError("experiment.max_samples must be null or at least 2.")

    X_sample, _, y_sample, _ = train_test_split(
        X,
        y,
        train_size=max_samples,
        stratify=y,
        random_state=random_state,
    )
    return X_sample.copy(), y_sample.copy(), True


def resolve_requested_methods(requested_method: str, configured_methods: list[str]) -> list[str]:
    """Resolve the CLI method selector against the configured method list."""
    normalized_config = [normalize_method_name(method) for method in configured_methods]

    if requested_method == "all":
        return normalized_config

    if requested_method not in normalized_config:
        valid = [*normalized_config, "all"]
        raise ValueError(f"Unknown method '{requested_method}'. Expected one of {valid}.")

    return [requested_method]


def _component_columns(n_components: int) -> list[str]:
    return [f"component_{index}" for index in range(1, n_components + 1)]


def _reduced_dataframe(
    reduced,
    original_index,
    y,
    *,
    fold: int | None = None,
    split: str | None = None,
) -> pd.DataFrame:
    reduced = np.asarray(reduced)
    df = pd.DataFrame(reduced, columns=_component_columns(reduced.shape[1]))
    df.insert(0, "original_index", list(original_index))
    df["class"] = list(y)
    if fold is not None:
        df["fold"] = fold
    if split is not None:
        df["split"] = split
    return df


def _save_fold_reduced_data(
    method: str,
    fold_index: int,
    X_train_reduced,
    X_test_reduced,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    reduced_dir: str | Path,
) -> None:
    method_dir = Path(reduced_dir) / method
    method_dir.mkdir(parents=True, exist_ok=True)
    train_df = _reduced_dataframe(
        X_train_reduced,
        X_train.index,
        y_train,
        fold=fold_index,
        split="train",
    )
    test_df = _reduced_dataframe(
        X_test_reduced,
        X_test.index,
        y_test,
        fold=fold_index,
        split="test",
    )
    train_df.to_csv(method_dir / f"fold_{fold_index}_train_reduced.csv", index=False)
    test_df.to_csv(method_dir / f"fold_{fold_index}_test_reduced.csv", index=False)

    metadata = {
        "method": method,
        "fold": fold_index,
        "fit_scope": "outer_training_fold",
        "used_for_cv_metrics": True,
        "notes": "Fold-level reduced files are the leakage-safe transformed data used in this fold.",
    }
    with (method_dir / f"fold_{fold_index}_reduced_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def _save_full_reduced_export(
    method: str,
    X: pd.DataFrame,
    y: pd.Series,
    config: dict,
) -> Path:
    """Fit a reporting-only full-dataset reducer after CV and save it."""
    output_config = config["outputs"]
    method_dir = Path(output_config["reduced_dir"]) / method
    method_dir.mkdir(parents=True, exist_ok=True)

    preprocessor = build_preprocessor(X, **config["preprocessing"])
    X_prepared = preprocessor.fit_transform(X)
    reducer_fit = fit_reducer(method, X_prepared, y, config, fold="full_export")
    reduced = reducer_fit.transform(X_prepared)

    reduced_df = _reduced_dataframe(reduced, X.index, y)
    reduced_path = method_dir / f"{method}_full_reduced.csv"
    reduced_df.to_csv(reduced_path, index=False)

    metadata = {
        "method": method,
        "source_data_path": config["data"]["raw_path"],
        "target_column": config["data"]["target_column"],
        "fit_scope": "full_dataset_reporting_export_only",
        "used_for_cv_metrics": False,
        "component_retention_rule": reducer_fit.selection_record.get("retention_strategy"),
        "selected_components": reducer_fit.selected_components,
        "class_labels": sorted(y.unique().tolist()),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "notes": (
            "This full reduced dataset is a reporting/export artifact only. "
            "It was not used to compute cross-validation metrics."
        ),
        "selection_metadata": reducer_fit.selection_record,
    }
    metadata.update(reducer_fit.metadata)
    metadata_path = method_dir / f"{method}_full_reduced_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    return reduced_path


def _run_single_method(
    method: str,
    X_used: pd.DataFrame,
    y_used: pd.Series,
    *,
    labels: list[int],
    config: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, list[dict], np.ndarray, np.ndarray]:
    """Run one DR-RF method through all folds and return its results."""
    experiment_config = config["experiment"]
    preprocessing_config = config["preprocessing"]
    model_config = config["model"]
    metrics_config = config["metrics"]
    output_config = config["outputs"]

    random_state = int(experiment_config.get("random_state", 42))
    n_splits = int(experiment_config.get("n_splits", 5))
    n_classes = len(labels)

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    per_fold_records = []
    component_records = []
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    roc_y_true = []
    roc_y_score = []
    pos_label = metrics_config.get("pos_label", 1)

    for fold_index, (train_index, test_index) in enumerate(splitter.split(X_used, y_used), start=1):
        X_train = X_used.iloc[train_index]
        X_test = X_used.iloc[test_index]
        y_train = y_used.iloc[train_index]
        y_test = y_used.iloc[test_index]

        # Leakage prevention: fit preprocessing only on the training fold.
        preprocessor = build_preprocessor(X_train, **preprocessing_config)
        X_train_prepared = preprocessor.fit_transform(X_train)
        X_test_prepared = preprocessor.transform(X_test)

        # Leakage prevention: select and fit DR components using training data only.
        reducer_fit = fit_reducer(method, X_train_prepared, y_train, config, fold=fold_index)
        component_records.append(reducer_fit.selection_record)
        X_train_reduced = reducer_fit.transform(X_train_prepared)
        X_test_reduced = reducer_fit.transform(X_test_prepared)

        model = build_random_forest(
            n_estimators=int(model_config.get("n_estimators", 100)),
            random_state=int(model_config.get("random_state", random_state)),
        )
        model.fit(X_train_reduced, y_train)
        y_pred = model.predict(X_test_reduced)
        class_probabilities = model.predict_proba(X_test_reduced)
        model_classes = list(model.classes_)
        if pos_label not in model_classes:
            raise ValueError(
                f"Cannot compute ROC curve for {method}: positive label {pos_label!r} "
                "was not present in the fitted classifier classes."
            )
        roc_y_true.extend(y_test.to_numpy())
        roc_y_score.extend(class_probabilities[:, model_classes.index(pos_label)])

        metrics = compute_metrics(
            y_test,
            y_pred,
            average=metrics_config.get("average", "binary"),
            pos_label=pos_label,
        )
        per_fold_records.append(
            {
                "method": method,
                "fold": fold_index,
                "n_train": len(train_index),
                "n_test": len(test_index),
                "selected_components": reducer_fit.selected_components,
                **metrics,
            }
        )
        confusion += fold_confusion_matrix(y_test, y_pred, labels=labels)

        if bool(output_config.get("save_fold_reduced_data", False)):
            _save_fold_reduced_data(
                method,
                fold_index,
                X_train_reduced,
                X_test_reduced,
                X_train,
                X_test,
                y_train,
                y_test,
                output_config["reduced_dir"],
            )

    per_fold_results = pd.DataFrame(per_fold_records)
    summary_results = summarize_results(per_fold_results)
    return (
        per_fold_results,
        summary_results,
        confusion,
        component_records,
        np.asarray(roc_y_true),
        np.asarray(roc_y_score),
    )


def run_experiments(
    X: pd.DataFrame,
    y: pd.Series,
    config: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Run all configured dimensionality-reduction methods with Random Forest."""
    return run_selected_experiments(X, y, config, requested_method="all")


def run_selected_experiments(
    X: pd.DataFrame,
    y: pd.Series,
    config: dict,
    *,
    requested_method: str = "all",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Run one requested method or all methods with method-scoped outputs."""
    experiment_config = config["experiment"]
    dr_config = config["dimensionality_reduction"]
    output_config = config["outputs"]

    random_state = int(experiment_config.get("random_state", 42))
    n_splits = int(experiment_config.get("n_splits", 5))
    max_samples = experiment_config.get("max_samples")

    methods = resolve_requested_methods(requested_method, dr_config["methods"])
    X_used, y_used, sampled = maybe_stratified_sample(
        X,
        y,
        max_samples=max_samples,
        random_state=random_state,
    )

    if sampled:
        print(f"Using stratified sample: {len(y_used):,} of {len(y):,} rows.")
    else:
        print(f"Using full dataset: {len(y_used):,} rows.")

    labels = sorted(y_used.unique().tolist())
    all_per_fold_results = []
    all_summary_results = []
    failures: dict[str, str] = {}

    print(f"Requested method: {requested_method}")
    print(f"StratifiedKFold splits: {n_splits}, random_state: {random_state}")
    for method in methods:
        print(f"\nRunning method: {method}")
        try:
            (
                per_fold_results,
                summary_results,
                confusion,
                component_records,
                roc_y_true,
                roc_y_score,
            ) = _run_single_method(
                method,
                X_used,
                y_used,
                labels=labels,
                config=config,
            )
        except ResourceLimitError as exc:
            failures[method] = str(exc)
            update_component_selection(
                [resource_limited_record(method, str(exc))],
                output_config["metrics_dir"],
                method=method,
            )
            print(f"Skipped {method}: {exc}")
            continue

        save_method_metrics(
            per_fold_results,
            summary_results,
            output_config["metrics_dir"],
            method=method,
        )
        update_component_selection(component_records, output_config["metrics_dir"], method=method)
        save_confusion_matrix_plot(
            confusion,
            labels=labels,
            method=method,
            output_dir=output_config["figures_dir"],
        )
        save_roc_curve_plot(
            roc_y_true,
            roc_y_score,
            pos_label=config["metrics"].get("pos_label", 1),
            method=method,
            output_dir=output_config["figures_dir"],
        )
        update_global_summary(summary_results, output_config["metrics_dir"])
        if bool(output_config.get("save_full_reduced_after_cv", True)):
            _save_full_reduced_export(method, X, y, config)
        all_per_fold_results.append(per_fold_results)
        all_summary_results.append(summary_results)

    combined_per_fold = (
        pd.concat(all_per_fold_results, ignore_index=True)
        if all_per_fold_results
        else pd.DataFrame()
    )
    combined_summary = (
        pd.concat(all_summary_results, ignore_index=True)
        if all_summary_results
        else pd.DataFrame()
    )

    return combined_per_fold, combined_summary, failures


__all__ = [
    "ResourceLimitError",
    "load_config",
    "maybe_stratified_sample",
    "resolve_requested_methods",
    "run_experiments",
    "run_selected_experiments",
]
