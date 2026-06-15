"""Data loading utilities for the MEFAR dimensionality-reduction study."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


def load_csv(raw_path: str | Path) -> pd.DataFrame:
    """Load the raw CSV after validating that it exists."""
    path = Path(raw_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def split_features_target(
    df: pd.DataFrame,
    target_column: str,
    drop_columns: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate predictors and labels after validating requested columns."""
    target = target_column.strip()
    if target not in df.columns:
        available = ", ".join(df.columns)
        raise ValueError(f"Target column '{target}' not found. Available columns: {available}")

    cleaned_drop_columns = [column.strip() for column in (drop_columns or [])]
    missing_drop_columns = [column for column in cleaned_drop_columns if column not in df.columns]
    if missing_drop_columns:
        raise ValueError(f"Drop columns not found in dataset: {missing_drop_columns}")

    columns_to_drop = [target, *cleaned_drop_columns]
    X = df.drop(columns=columns_to_drop)
    y = df[target]
    return X, y


def load_features_and_target(
    raw_path: str | Path,
    target_column: str,
    drop_columns: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load the dataset and return predictors plus target labels."""
    df = load_csv(raw_path)
    return split_features_target(df, target_column, drop_columns)
