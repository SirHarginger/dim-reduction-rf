"""Preprocessing builders fitted inside each cross-validation fold."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(
    X: pd.DataFrame,
    *,
    handle_missing: bool = True,
    encode_categorical: bool = True,
    scale_features: bool = True,
) -> ColumnTransformer:
    """Build a ColumnTransformer from the columns present in the training fold."""
    numeric_columns = X.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = X.select_dtypes(exclude=np.number).columns.tolist()

    transformers = []

    if numeric_columns:
        numeric_steps = []
        if handle_missing:
            numeric_steps.append(("imputer", SimpleImputer(strategy="median")))
        if scale_features:
            numeric_steps.append(("scaler", StandardScaler()))

        numeric_transformer = Pipeline(numeric_steps) if numeric_steps else "passthrough"
        transformers.append(("numeric", numeric_transformer, numeric_columns))

    if categorical_columns:
        if encode_categorical:
            categorical_steps = []
            if handle_missing:
                categorical_steps.append(("imputer", SimpleImputer(strategy="most_frequent")))
            categorical_steps.append(
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                )
            )
            categorical_transformer = Pipeline(categorical_steps)
        else:
            categorical_transformer = "passthrough"

        transformers.append(("categorical", categorical_transformer, categorical_columns))

    if not transformers:
        raise ValueError("No predictor columns are available for preprocessing.")

    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)
