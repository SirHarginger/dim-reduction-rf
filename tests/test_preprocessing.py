import pandas as pd

from src.dimensionality_reduction import DR_METHODS, build_dimensionality_reducer
from src.evaluation import compute_metrics, update_global_summary
from src.preprocessing import build_preprocessor


def test_preprocessor_transforms_numeric_and_categorical_columns():
    X = pd.DataFrame(
        {
            "numeric": [1.0, None, 3.0],
            "category": ["a", "b", None],
        }
    )

    preprocessor = build_preprocessor(X)
    transformed = preprocessor.fit_transform(X)

    assert transformed.shape[0] == 3


def test_dr_factory_recognizes_all_methods():
    for method in DR_METHODS:
        reducer = build_dimensionality_reducer(
            method,
            n_components=2,
            n_features=5,
            n_classes=2,
            random_state=42,
        )
        assert reducer is not None


def test_evaluation_metrics_return_expected_keys():
    metrics = compute_metrics([0, 1, 1, 0], [0, 1, 0, 0], average="binary", pos_label=1)

    assert set(metrics) == {"accuracy", "precision", "recall", "f1", "mcc"}


def test_global_summary_replaces_existing_method_row(tmp_path):
    first = pd.DataFrame(
        [
            {
                "method": "PCA",
                "accuracy_mean": 0.8,
                "accuracy_std": 0.1,
                "precision_mean": 0.8,
                "precision_std": 0.1,
                "recall_mean": 0.8,
                "recall_std": 0.1,
                "f1_mean": 0.8,
                "f1_std": 0.1,
                "mcc_mean": 0.6,
                "mcc_std": 0.1,
            }
        ]
    )
    second = first.copy()
    second.loc[0, "accuracy_mean"] = 0.9

    update_global_summary(first, tmp_path)
    update_global_summary(second, tmp_path)

    saved = pd.read_csv(tmp_path / "summary_results.csv")
    assert saved["method"].tolist() == ["PCA"]
    assert saved.loc[0, "accuracy_mean"] == 0.9
