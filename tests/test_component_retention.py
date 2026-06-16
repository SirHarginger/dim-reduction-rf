from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.dimensionality_reduction import ResourceLimitError
from src.component_retention import automatic_candidate_components, fit_reducer
from src.pipeline import (
    run_kpca_subset_experiment,
    run_nca_subset_experiment,
    run_selected_experiments,
    stratified_sample_positions,
)


def _small_config(tmp_path):
    return {
        "data": {
            "raw_path": "data/raw/MEFAR_MID22.csv",
            "target_column": "class",
            "drop_columns": [],
        },
        "experiment": {
            "random_state": 42,
            "n_splits": 2,
            "max_samples": None,
        },
        "preprocessing": {
            "handle_missing": True,
            "encode_categorical": True,
            "scale_features": True,
        },
        "dimensionality_reduction": {
            "methods": ["PCA", "ICA", "LDA", "NPCA", "KPCA", "NCA"],
            "component_retention": {
                "pca_variance_threshold": 0.95,
                "npca_variance_threshold": 0.95,
                "kpca_kernel_eigenvalue_threshold": 0.95,
                "validation_metric": "mcc",
                "validation_inner_splits": 2,
                "validation_candidate_components": "auto",
            },
            "npca": {
                "polynomial_degree": 2,
                "include_bias": False,
            },
            "kpca": {
                "mode": "exact",
                "allow_full_dataset_exact": False,
                "kernel": "rbf",
                "gamma": None,
            },
            "ica": {
                "random_state": 42,
                "max_iter": 100,
                "tol": 0.0001,
            },
            "nca": {
                "random_state": 42,
                "max_iter": 20,
                "tol": 0.0001,
            },
        },
        "model": {
            "name": "RandomForest",
            "n_estimators": 5,
            "random_state": 42,
        },
        "metrics": {
            "average": "binary",
            "pos_label": 1,
        },
        "resource_checks": {
            "expensive_methods": ["KPCA", "NCA"],
            "max_train_rows": 1000,
        },
        "outputs": {
            "metrics_dir": str(tmp_path / "metrics"),
            "figures_dir": str(tmp_path / "figures"),
            "logs_dir": str(tmp_path / "logs"),
            "samples_dir": str(tmp_path / "samples"),
            "reduced_dir": str(tmp_path / "reduced"),
            "save_full_reduced_after_cv": True,
            "save_fold_reduced_data": False,
        },
    }


def _small_dataset():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(24, 4)), columns=["a", "b", "c", "d"])
    y = pd.Series([0, 1] * 12, name="class")
    return X, y


def test_pca_retention_strategy_records_variance_threshold(tmp_path):
    X, y = _small_dataset()
    result = fit_reducer("PCA", X, y, _small_config(tmp_path), fold=1)

    assert result.selection_record["retention_strategy"] == "pca_95_percent_cumulative_variance"
    assert result.selection_record["variance_or_eigenvalue_threshold"] == 0.95
    assert result.selected_components >= 1


def test_lda_binary_component_count_is_one(tmp_path):
    X, y = _small_dataset()
    result = fit_reducer("LDA", X, y, _small_config(tmp_path), fold=1)

    assert result.selected_components == 1
    assert result.selection_record["lda_component_limit"] == 1


def test_npca_configuration_exists(tmp_path):
    config = _small_config(tmp_path)

    assert config["dimensionality_reduction"]["npca"]["polynomial_degree"] == 2
    assert config["dimensionality_reduction"]["npca"]["include_bias"] is False


def test_ica_nca_validation_candidate_hook_is_auto(tmp_path):
    retention_config = _small_config(tmp_path)["dimensionality_reduction"]["component_retention"]

    assert automatic_candidate_components(17, retention_config) == list(range(1, 18))


def test_kpca_exact_retention_records_kernel_energy(tmp_path):
    X, y = _small_dataset()
    config = _small_config(tmp_path)
    config["dimensionality_reduction"]["kpca"]["mode"] = "exact"
    config["dimensionality_reduction"]["kpca"]["allow_full_dataset_exact"] = True
    config["resource_checks"]["max_train_rows"] = None

    result = fit_reducer("KPCA", X, y, config, fold=1)
    transformed = result.transform(X)

    assert result.selection_record["retention_strategy"] == "kpca_positive_kernel_eigenvalue_energy"
    assert result.selection_record["kernel"] == "rbf"
    assert result.selected_components >= 1
    assert transformed.shape == (len(X), result.selected_components)


def test_full_exact_kpca_is_disabled_by_default(tmp_path):
    X, y = _small_dataset()
    config = _small_config(tmp_path)

    with pytest.raises(ResourceLimitError):
        fit_reducer("KPCA", X, y, config, fold=1)


def test_kpca_approximation_runs_past_exact_resource_limit(tmp_path):
    X, y = _small_dataset()
    config = _small_config(tmp_path)
    config["dimensionality_reduction"]["kpca"].update(
        {
            "mode": "approximate",
            "nystroem_components": 8,
            "batch_size": 8,
        }
    )
    config["resource_checks"]["max_train_rows"] = 5

    result = fit_reducer("KPCA", X, y, config, fold=1)
    transformed = result.transform(X)

    assert result.selection_record["retention_strategy"] == "nystroem_kpca_incremental_pca_variance"
    assert result.selection_record["approximation"] == "nystroem"
    assert 1 <= result.selected_components <= 8
    assert transformed.shape == (len(X), result.selected_components)


def test_all_methods_record_publication_metadata(tmp_path):
    X, y = _small_dataset()
    config = _small_config(tmp_path)
    config["dimensionality_reduction"]["component_retention"]["validation_candidate_components"] = [1, 2]
    config["dimensionality_reduction"]["kpca"]["allow_full_dataset_exact"] = True
    config["resource_checks"]["max_train_rows"] = None

    expected_fit_uses_labels = {
        "PCA": False,
        "ICA": False,
        "LDA": True,
        "NPCA": False,
        "KPCA": False,
        "NCA": True,
    }

    for method, fit_uses_labels in expected_fit_uses_labels.items():
        result = fit_reducer(method, X, y, config, fold=1)

        assert result.selection_record["sklearn_estimator"]
        assert result.selection_record["fit_uses_labels"] is fit_uses_labels
        assert "selection_uses_labels" in result.selection_record
        assert result.selected_components >= 1

        if method in {"ICA", "NCA"}:
            assert result.selection_record["validation_scores_by_candidate"]


def test_stratified_sample_positions_preserve_balance():
    _, y = _small_dataset()

    positions = stratified_sample_positions(y, sample_size=10, random_state=42)
    sampled_counts = y.iloc[positions].value_counts().sort_index().to_dict()

    assert len(positions) == 10
    assert sampled_counts == {0: 5, 1: 5}


def test_kpca_subset_experiment_saves_seed_scoped_outputs(tmp_path):
    X, y = _small_dataset()
    config = _small_config(tmp_path)
    config["outputs"]["save_full_reduced_after_cv"] = False

    per_fold, summary, failures = run_kpca_subset_experiment(
        X,
        y,
        config,
        sample_size=10,
        sample_seeds=[42],
    )

    assert failures == {}
    assert set(summary["method"]) == {"PCA", "KPCA"}
    assert set(per_fold["sample_seed"]) == {42}
    assert Path(config["outputs"]["samples_dir"], "kpca_subset_indices", "kpca_subset_seed_42_indices.csv").exists()
    assert Path(config["outputs"]["metrics_dir"], "kpca_subset", "kpca_subset_summary_results.csv").exists()
    assert Path(config["outputs"]["metrics_dir"], "kpca_subset", "seed_42", "KPCA_summary_results.csv").exists()
    assert Path(config["outputs"]["figures_dir"], "kpca_subset", "seed_42", "roc_curves", "KPCA_roc_curve.png").exists()


def test_nca_subset_experiment_saves_seed_scoped_outputs(tmp_path):
    X, y = _small_dataset()
    config = _small_config(tmp_path)
    config["outputs"]["save_full_reduced_after_cv"] = False
    config["dimensionality_reduction"]["component_retention"]["validation_candidate_components"] = [1, 2]

    per_fold, summary, failures = run_nca_subset_experiment(
        X,
        y,
        config,
        sample_size=10,
        sample_seeds=[42],
    )

    assert failures == {}
    assert set(summary["method"]) == {"PCA", "NCA"}
    assert set(per_fold["sample_seed"]) == {42}
    assert Path(config["outputs"]["samples_dir"], "nca_subset_indices", "nca_subset_seed_42_indices.csv").exists()
    assert Path(config["outputs"]["metrics_dir"], "nca_subset", "nca_subset_summary_results.csv").exists()
    assert Path(config["outputs"]["metrics_dir"], "nca_subset", "seed_42", "NCA_summary_results.csv").exists()
    assert Path(config["outputs"]["figures_dir"], "nca_subset", "seed_42", "roc_curves", "NCA_roc_curve.png").exists()


def test_component_selection_and_full_reduced_metadata_are_saved(tmp_path):
    X, y = _small_dataset()
    config = _small_config(tmp_path)

    run_selected_experiments(X, y, config, requested_method="PCA")

    assert Path(config["outputs"]["metrics_dir"], "component_selection.csv").exists()
    assert Path(config["outputs"]["figures_dir"], "roc_curves", "PCA_roc_curve.png").exists()
    metadata_path = Path(config["outputs"]["reduced_dir"], "PCA", "PCA_full_reduced_metadata.json")
    assert metadata_path.exists()
    assert "reporting/export artifact only" in metadata_path.read_text(encoding="utf-8")


def test_single_method_cli_help_still_works():
    result = subprocess.run(
        [sys.executable, "src/run_experiments.py", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "--method {PCA,ICA,LDA,NPCA,KPCA,NCA,all}" in result.stdout
    assert "--experiment {full,kpca_subset,nca_subset}" in result.stdout


def test_full_kpca_cli_is_blocked_with_subset_guidance():
    result = subprocess.run(
        [sys.executable, "src/run_experiments.py", "--method", "KPCA"],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert "Full-dataset exact KPCA is disabled" in result.stderr
    assert "--experiment kpca_subset" in result.stderr
    assert "Traceback" not in result.stderr


def test_full_nca_cli_is_blocked_with_subset_guidance():
    result = subprocess.run(
        [sys.executable, "src/run_experiments.py", "--method", "NCA"],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert "Full-dataset NCA is disabled" in result.stderr
    assert "--experiment nca_subset" in result.stderr
    assert "Traceback" not in result.stderr
