from pathlib import Path

import pytest

from src.pipeline import load_config, resolve_requested_methods


def test_config_loads():
    config = load_config("config.yaml")

    assert config["data"]["target_column"] == "class"
    assert config["experiment"]["max_samples"] is None
    assert config["dimensionality_reduction"]["methods"] == ["PCA", "ICA", "LDA", "NPCA"]
    assert "component_retention" in config["dimensionality_reduction"]
    assert config["dimensionality_reduction"]["kpca"]["mode"] == "exact"
    assert config["dimensionality_reduction"]["kpca"]["allow_full_dataset_exact"] is False
    assert config["resource_checks"]["expensive_methods"] == ["KPCA", "NCA"]
    assert config["resource_checks"]["max_train_rows"] == 10000
    assert config["outputs"]["save_full_reduced_after_cv"] is False
    assert config["kpca_subset"]["sample_size"] == 10000
    assert config["kpca_subset"]["sample_seeds"] == [42, 123, 2025]
    assert config["nca_subset"]["sample_size"] == 10000
    assert config["nca_subset"]["sample_seeds"] == [42, 123, 2025]
    assert Path(config["data"]["raw_path"]).exists()


def test_resolve_requested_methods_all_and_single():
    methods = ["PCA", "ICA", "LDA", "NPCA", "KPCA", "NCA"]

    assert resolve_requested_methods("all", methods) == methods
    assert resolve_requested_methods("PCA", methods) == ["PCA"]


def test_resolve_requested_methods_requires_exact_names():
    methods = ["PCA", "ICA", "LDA", "NPCA", "KPCA", "NCA"]

    with pytest.raises(ValueError):
        resolve_requested_methods("pca", methods)


def test_resolve_requested_methods_rejects_kpca_when_not_configured():
    methods = ["PCA", "ICA", "LDA", "NPCA", "NCA"]

    with pytest.raises(ValueError):
        resolve_requested_methods("KPCA", methods)
