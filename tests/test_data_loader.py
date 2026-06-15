from pathlib import Path

import pandas as pd

from src.data_loader import load_features_and_target


def test_configured_data_path_exists():
    assert Path("data/raw/MEFAR_MID22.csv").exists()


def test_data_loader_strips_columns_and_separates_target(tmp_path):
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame(
        {
            " feature_a": [1.0, 2.0],
            "feature_b ": [3.0, 4.0],
            " class ": [0, 1],
        }
    ).to_csv(csv_path, index=False)

    X, y = load_features_and_target(csv_path, "class")

    assert X.columns.tolist() == ["feature_a", "feature_b"]
    assert y.tolist() == [0, 1]
