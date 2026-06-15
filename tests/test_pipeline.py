from pathlib import Path

import pytest

from src.pipeline import load_config, resolve_requested_methods


def test_config_loads():
    config = load_config("config.yaml")

    assert config["data"]["target_column"] == "class"
    assert config["experiment"]["max_samples"] is None
    assert config["dimensionality_reduction"]["methods"] == ["PCA", "ICA", "LDA", "NPCA", "KPCA", "NCA"]
    assert "component_retention" in config["dimensionality_reduction"]
    assert config["dimensionality_reduction"]["kpca"]["mode"] == "exact"
    assert config["resource_checks"]["max_train_rows"] is None
    assert config["outputs"]["save_full_reduced_after_cv"] is False
    assert Path(config["data"]["raw_path"]).exists()


def test_resolve_requested_methods_all_and_single():
    methods = ["PCA", "ICA", "LDA", "NPCA", "KPCA", "NCA"]

    assert resolve_requested_methods("all", methods) == methods
    assert resolve_requested_methods("PCA", methods) == ["PCA"]


def test_resolve_requested_methods_requires_exact_names():
    methods = ["PCA", "ICA", "LDA", "NPCA", "KPCA", "NCA"]

    with pytest.raises(ValueError):
        resolve_requested_methods("pca", methods)
