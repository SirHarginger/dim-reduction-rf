"""Dimensionality-reduction factory for the fixed study methods."""

from __future__ import annotations

from math import comb
from typing import Iterable

from sklearn.decomposition import FastICA, KernelPCA, PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import NeighborhoodComponentsAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures


DR_METHODS = ("PCA", "ICA", "LDA", "NPCA", "KPCA", "NCA")
SUPERVISED_METHODS = {"LDA", "NCA"}
EXPENSIVE_EXACT_METHODS = {"KPCA", "NCA"}


class ResourceLimitError(RuntimeError):
    """Raised when an exact DR method is likely unsafe for local resources."""


def normalize_method_name(method: str) -> str:
    """Normalize and validate a dimensionality-reduction method name."""
    normalized = method.strip().upper()
    if normalized not in DR_METHODS:
        raise ValueError(f"Unknown dimensionality-reduction method '{method}'. Expected one of {DR_METHODS}.")
    return normalized


def _poly_feature_count(n_features: int, degree: int) -> int:
    return comb(n_features + degree, degree) - 1


def _bounded_n_components(
    method: str,
    requested_components: int,
    n_features: int,
    *,
    n_classes: int | None = None,
    npca_degree: int = 2,
) -> int:
    if requested_components < 1:
        raise ValueError("n_components must be at least 1.")

    max_components = n_features
    if method == "LDA":
        if n_classes is None:
            raise ValueError("LDA requires the number of classes to bound n_components.")
        max_components = min(n_features, n_classes - 1)
    elif method == "NPCA":
        max_components = _poly_feature_count(n_features, npca_degree)

    if max_components < 1:
        raise ValueError(f"{method} cannot be fitted with the available classes/features.")

    return min(requested_components, max_components)


def check_resource_requirements(
    method: str,
    n_train_rows: int,
    *,
    expensive_methods: Iterable[str] = EXPENSIVE_EXACT_METHODS,
    max_train_rows: int | None = 50000,
) -> None:
    """Stop before exact O(n^2) methods are attempted on unsafe local sizes."""
    normalized = normalize_method_name(method)
    expensive = {item.strip().upper() for item in expensive_methods}

    if max_train_rows is None or normalized not in expensive:
        return

    if n_train_rows <= max_train_rows:
        return

    raise ResourceLimitError(
        f"{normalized} is configured for {n_train_rows:,} training rows in a fold. "
        f"Exact {normalized} can require O(n^2) memory/time and is blocked by the local "
        f"resource safeguard of {max_train_rows:,} rows. The dataset has not been sampled "
        "or approximated. To run the full method, use suitable high-memory/HPC resources "
        "and set resource_checks.max_train_rows to null, or explicitly approve a smaller "
        "max_samples value for smoke testing."
    )


def build_dimensionality_reducer(
    method: str,
    *,
    n_components: int,
    n_features: int,
    n_classes: int | None = None,
    random_state: int = 42,
    npca_degree: int = 2,
    kpca_kernel: str = "rbf",
):
    """Create one of the six approved dimensionality-reduction methods."""
    normalized = normalize_method_name(method)
    components = _bounded_n_components(
        normalized,
        n_components,
        n_features,
        n_classes=n_classes,
        npca_degree=npca_degree,
    )

    if normalized == "PCA":
        return PCA(n_components=components, random_state=random_state)
    if normalized == "ICA":
        return FastICA(n_components=components, random_state=random_state, whiten="unit-variance")
    if normalized == "LDA":
        return LinearDiscriminantAnalysis(n_components=components)
    if normalized == "NPCA":
        # NPCA is operationalized for this study as polynomial nonlinear
        # feature expansion followed by PCA, not as a neural autoencoder.
        return Pipeline(
            steps=[
                ("polynomial_features", PolynomialFeatures(degree=npca_degree, include_bias=False)),
                ("pca", PCA(n_components=components, random_state=random_state)),
            ]
        )
    if normalized == "KPCA":
        return KernelPCA(n_components=components, kernel=kpca_kernel, n_jobs=-1, random_state=random_state)
    if normalized == "NCA":
        return NeighborhoodComponentsAnalysis(n_components=components, random_state=random_state)

    raise ValueError(f"Unhandled dimensionality-reduction method: {method}")
