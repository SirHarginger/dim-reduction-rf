"""Method-specific component-retention logic for dimensionality reduction."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.decomposition import FastICA, IncrementalPCA, KernelPCA, PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.kernel_approximation import Nystroem
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NeighborhoodComponentsAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from src.dimensionality_reduction import ResourceLimitError, check_resource_requirements, normalize_method_name
from src.evaluation import compute_metrics
from src.models import build_random_forest


STATUS_SUCCESS = "success"
STATUS_RESOURCE_LIMITED = "resource_limited"


@dataclass
class ReductionFit:
    """A fitted dimensionality reducer plus its selection metadata."""

    method: str
    transformer: Any
    selected_components: int
    selection_record: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)
    slice_components: bool = False

    def transform(self, X) -> np.ndarray:
        X = _as_array(X)
        transformed = self.transformer.transform(X)
        transformed = _as_array(transformed)
        if transformed.ndim == 1:
            transformed = transformed.reshape(-1, 1)
        if self.slice_components:
            transformed = transformed[:, : self.selected_components]
        return transformed


class NystroemIncrementalKPCA:
    """Approximate KPCA using Nyström kernel features and batched PCA."""

    def __init__(
        self,
        *,
        kernel: str,
        gamma,
        nystroem_components: int,
        batch_size: int,
        random_state: int,
        n_jobs: int = -1,
    ) -> None:
        self.kernel = kernel
        self.gamma = gamma
        self.nystroem_components = nystroem_components
        self.batch_size = max(batch_size, nystroem_components)
        self.selected_components = nystroem_components
        self.nystroem = Nystroem(
            kernel=kernel,
            gamma=gamma,
            n_components=nystroem_components,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        self.pca = IncrementalPCA(n_components=nystroem_components, batch_size=self.batch_size)
        self.explained_variance_ratio_ = np.array([])
        self.cumulative_explained_variance_ = np.array([])

    def _fit_slices(self, n_rows: int):
        start = 0
        while start < n_rows:
            end = min(start + self.batch_size, n_rows)
            if n_rows - end and n_rows - end < self.nystroem_components:
                end = n_rows
            yield slice(start, end)
            start = end

    def _transform_slices(self, n_rows: int):
        for start in range(0, n_rows, self.batch_size):
            yield slice(start, min(start + self.batch_size, n_rows))

    def fit(self, X, y=None):
        self.nystroem.fit(X)
        for rows in self._fit_slices(X.shape[0]):
            kernel_features = self.nystroem.transform(X[rows])
            self.pca.partial_fit(kernel_features)

        self.explained_variance_ratio_ = np.asarray(self.pca.explained_variance_ratio_, dtype=float)
        self.cumulative_explained_variance_ = np.cumsum(self.explained_variance_ratio_)
        return self

    def transform(self, X) -> np.ndarray:
        transformed_batches = []
        for rows in self._transform_slices(X.shape[0]):
            kernel_features = self.nystroem.transform(X[rows])
            reduced = self.pca.transform(kernel_features)
            transformed_batches.append(reduced[:, : self.selected_components])

        if not transformed_batches:
            return np.empty((0, self.selected_components))
        return np.vstack(transformed_batches)


def _as_array(X) -> np.ndarray:
    if hasattr(X, "toarray"):
        X = X.toarray()
    return np.asarray(X)


def _json_list(values) -> str:
    return json.dumps([float(value) for value in values])


def _json_candidate_scores(scores_by_candidate: dict[int, list[float]]) -> str:
    return json.dumps(
        {
            str(candidate): {
                "fold_scores": [float(score) for score in scores],
                "mean_score": float(np.mean(scores)),
            }
            for candidate, scores in scores_by_candidate.items()
        }
    )


def _component_record(
    *,
    method: str,
    fold: int | str,
    retention_strategy: str,
    selected_components: int | None,
    status: str = STATUS_SUCCESS,
    notes: str = "",
    **kwargs,
) -> dict[str, Any]:
    record = {
        "method": method,
        "fold": fold,
        "retention_strategy": retention_strategy,
        "selected_components": selected_components,
        "candidate_components": kwargs.pop("candidate_components", ""),
        "selection_metric": kwargs.pop("selection_metric", ""),
        "selection_score": kwargs.pop("selection_score", ""),
        "status": status,
        "notes": notes,
    }
    record.update(kwargs)
    return record


def automatic_candidate_components(n_features: int, retention_config: dict) -> list[int]:
    """Return validation candidates for ICA/NCA."""
    configured = retention_config.get("validation_candidate_components", "auto")
    if configured == "auto":
        upper = min(n_features, 17)
        return list(range(1, upper + 1))

    candidates = sorted({int(value) for value in configured})
    candidates = [value for value in candidates if 1 <= value <= n_features]
    if not candidates:
        raise ValueError("No valid validation_candidate_components remain after feature bounds are applied.")
    return candidates


def _metric_name(config: dict) -> str:
    metric = config["dimensionality_reduction"]["component_retention"].get("validation_metric", "mcc")
    if metric != "mcc":
        raise ValueError("Only validation_metric: mcc is supported for ICA/NCA component selection.")
    return metric


def _build_fixed_component_reducer(method: str, n_components: int, config: dict):
    dr_config = config["dimensionality_reduction"]
    random_state = int(config["experiment"].get("random_state", 42))

    if method == "ICA":
        ica_config = dr_config.get("ica", {})
        return FastICA(
            n_components=n_components,
            random_state=int(ica_config.get("random_state", random_state)),
            max_iter=int(ica_config.get("max_iter", 1000)),
            tol=float(ica_config.get("tol", 0.0001)),
            whiten="unit-variance",
        )

    if method == "NCA":
        nca_config = dr_config.get("nca", {})
        return NeighborhoodComponentsAnalysis(
            n_components=n_components,
            random_state=int(nca_config.get("random_state", random_state)),
            max_iter=int(nca_config.get("max_iter", 100)),
            tol=float(nca_config.get("tol", 0.0001)),
        )

    raise ValueError(f"Validation-based selection is not defined for {method}.")


def _fit_fixed_component_reducer(reducer, method: str, X_train, y_train):
    if method == "NCA":
        reducer.fit(X_train, y_train)
    else:
        reducer.fit(X_train)
    return reducer


def _select_components_by_inner_validation(
    method: str,
    X_train,
    y_train,
    config: dict,
) -> tuple[int, float, list[int], int, dict[int, list[float]]]:
    """Select ICA/NCA components with inner CV inside the outer training fold."""
    X_train = _as_array(X_train)
    retention_config = config["dimensionality_reduction"]["component_retention"]
    candidates = automatic_candidate_components(X_train.shape[1], retention_config)
    requested_splits = int(retention_config.get("validation_inner_splits", 3))
    class_counts = np.unique(y_train, return_counts=True)[1]
    inner_splits = min(requested_splits, int(class_counts.min()))
    if inner_splits < 2:
        raise ValueError("At least two samples per class are required for inner validation.")

    metric = _metric_name(config)
    splitter = StratifiedKFold(
        n_splits=inner_splits,
        shuffle=True,
        random_state=int(config["experiment"].get("random_state", 42)),
    )

    best_components = candidates[0]
    best_score = -np.inf
    scores_by_candidate = {}

    for candidate in candidates:
        scores = []
        for inner_train_index, inner_validation_index in splitter.split(X_train, y_train):
            X_inner_train = X_train[inner_train_index]
            X_inner_validation = X_train[inner_validation_index]
            y_inner_train = y_train.iloc[inner_train_index] if hasattr(y_train, "iloc") else y_train[inner_train_index]
            y_inner_validation = (
                y_train.iloc[inner_validation_index] if hasattr(y_train, "iloc") else y_train[inner_validation_index]
            )

            reducer = _build_fixed_component_reducer(method, candidate, config)
            _fit_fixed_component_reducer(reducer, method, X_inner_train, y_inner_train)

            X_inner_train_reduced = reducer.transform(X_inner_train)
            X_inner_validation_reduced = reducer.transform(X_inner_validation)
            model = build_random_forest(
                n_estimators=int(config["model"].get("n_estimators", 100)),
                random_state=int(config["model"].get("random_state", config["experiment"].get("random_state", 42))),
            )
            model.fit(X_inner_train_reduced, y_inner_train)
            y_pred = model.predict(X_inner_validation_reduced)
            scores.append(
                compute_metrics(
                    y_inner_validation,
                    y_pred,
                    average=config["metrics"].get("average", "binary"),
                    pos_label=config["metrics"].get("pos_label", 1),
                )[metric]
            )

        mean_score = float(np.mean(scores))
        scores_by_candidate[candidate] = scores
        if mean_score > best_score:
            best_score = mean_score
            best_components = candidate

    return best_components, best_score, candidates, inner_splits, scores_by_candidate


def _positive_energy_components(values: np.ndarray, threshold: float) -> tuple[int, float]:
    positive = np.asarray(values, dtype=float)
    positive = positive[positive > 0]
    if positive.size == 0:
        raise ValueError("No positive eigenvalue mass is available for KPCA component retention.")

    cumulative = np.cumsum(positive) / positive.sum()
    selected = int(np.searchsorted(cumulative, threshold, side="left") + 1)
    selected = min(selected, positive.size)
    return selected, float(cumulative[selected - 1])


def _retain_kernel_pca_components(reducer: KernelPCA, n_components: int) -> KernelPCA:
    """Keep only the retained exact KPCA components before downstream transforms."""
    reducer.eigenvalues_ = reducer.eigenvalues_[:n_components]
    reducer.eigenvectors_ = reducer.eigenvectors_[:, :n_components]
    if hasattr(reducer, "X_transformed_fit_"):
        reducer.X_transformed_fit_ = reducer.X_transformed_fit_[:, :n_components]
    return reducer


def fit_reducer(method: str, X_train, y_train, config: dict, *, fold: int | str) -> ReductionFit:
    """Fit one dimensionality reducer using its method-specific retention rule."""
    method = normalize_method_name(method)
    X_train = _as_array(X_train)
    dr_config = config["dimensionality_reduction"]
    retention_config = dr_config["component_retention"]
    random_state = int(config["experiment"].get("random_state", 42))
    n_features = X_train.shape[1]
    class_labels = sorted(np.unique(y_train).tolist())
    n_classes = len(class_labels)

    if method == "PCA":
        threshold = float(retention_config.get("pca_variance_threshold", 0.95))
        reducer = PCA(n_components=threshold, svd_solver="full", random_state=random_state)
        reducer.fit(X_train)
        selected = int(reducer.n_components_)
        cumulative = np.cumsum(reducer.explained_variance_ratio_)
        record = _component_record(
            method=method,
            fold=fold,
            retention_strategy="pca_95_percent_cumulative_variance",
            selected_components=selected,
            sklearn_estimator="sklearn.decomposition.PCA",
            fit_uses_labels=False,
            selection_uses_labels=False,
            variance_or_eigenvalue_threshold=threshold,
            cumulative_value_reached=float(cumulative[-1]),
            explained_variance_ratio=_json_list(reducer.explained_variance_ratio_),
            cumulative_explained_variance=_json_list(cumulative),
        )
        return ReductionFit(method, reducer, selected, record)

    if method == "LDA":
        selected = min(n_classes - 1, n_features)
        reducer = LinearDiscriminantAnalysis(n_components=selected)
        reducer.fit(X_train, y_train)
        record = _component_record(
            method=method,
            fold=fold,
            retention_strategy="lda_maximum_discriminant_dimensions",
            selected_components=selected,
            sklearn_estimator="sklearn.discriminant_analysis.LinearDiscriminantAnalysis",
            fit_uses_labels=True,
            selection_uses_labels=True,
            number_of_classes=n_classes,
            lda_component_limit=n_classes - 1,
            notes="Binary classification constrains LDA to one discriminant component.",
        )
        return ReductionFit(method, reducer, selected, record)

    if method == "NPCA":
        threshold = float(retention_config.get("npca_variance_threshold", 0.95))
        npca_config = dr_config.get("npca", {})
        degree = int(npca_config.get("polynomial_degree", 2))
        include_bias = bool(npca_config.get("include_bias", False))
        reducer = Pipeline(
            steps=[
                ("polynomial_features", PolynomialFeatures(degree=degree, include_bias=include_bias)),
                ("pca", PCA(n_components=threshold, svd_solver="full", random_state=random_state)),
            ]
        )
        reducer.fit(X_train)
        polynomial = reducer.named_steps["polynomial_features"]
        pca = reducer.named_steps["pca"]
        selected = int(pca.n_components_)
        cumulative = np.cumsum(pca.explained_variance_ratio_)
        record = _component_record(
            method=method,
            fold=fold,
            retention_strategy="polynomial_expansion_then_pca_95_percent_cumulative_variance",
            selected_components=selected,
            sklearn_estimator="sklearn.preprocessing.PolynomialFeatures + sklearn.decomposition.PCA",
            fit_uses_labels=False,
            selection_uses_labels=False,
            variance_or_eigenvalue_threshold=threshold,
            cumulative_value_reached=float(cumulative[-1]),
            polynomial_degree=degree,
            expanded_feature_count=int(polynomial.n_output_features_),
            explained_variance_ratio=_json_list(pca.explained_variance_ratio_),
            cumulative_explained_variance=_json_list(cumulative),
            notes="Operational NPCA definition: PolynomialFeatures followed by PCA.",
        )
        return ReductionFit(
            method,
            reducer,
            selected,
            record,
            metadata={
                "polynomial_degree": degree,
                "expanded_feature_count": int(polynomial.n_output_features_),
            },
        )

    if method == "KPCA":
        threshold = float(retention_config.get("kpca_kernel_eigenvalue_threshold", 0.95))
        kpca_config = dr_config.get("kpca", {})
        kpca_mode = kpca_config.get("mode", "exact").strip().lower()
        if kpca_mode in {"approximate", "nystroem"}:
            requested_components = int(kpca_config.get("nystroem_components", 128))
            if requested_components < 1:
                raise ValueError("dimensionality_reduction.kpca.nystroem_components must be at least 1.")
            nystroem_components = min(requested_components, X_train.shape[0])
            batch_size = int(kpca_config.get("batch_size", 8192))
            if batch_size < 1:
                raise ValueError("dimensionality_reduction.kpca.batch_size must be at least 1.")
            reducer = NystroemIncrementalKPCA(
                kernel=kpca_config.get("kernel", "rbf"),
                gamma=kpca_config.get("gamma"),
                nystroem_components=nystroem_components,
                batch_size=batch_size,
                random_state=random_state,
            )
            reducer.fit(X_train)
            cumulative = reducer.cumulative_explained_variance_
            selected = int(np.searchsorted(cumulative, threshold, side="left") + 1)
            selected = min(selected, nystroem_components)

            max_output_components = kpca_config.get("max_output_components")
            if max_output_components is not None:
                if int(max_output_components) < 1:
                    raise ValueError("dimensionality_reduction.kpca.max_output_components must be null or at least 1.")
                selected = min(selected, int(max_output_components))

            reducer.selected_components = selected
            record = _component_record(
                method=method,
                fold=fold,
                retention_strategy="nystroem_kpca_incremental_pca_variance",
                selected_components=selected,
                candidate_components=nystroem_components,
                sklearn_estimator="sklearn.kernel_approximation.Nystroem + sklearn.decomposition.IncrementalPCA",
                fit_uses_labels=False,
                selection_uses_labels=False,
                variance_or_eigenvalue_threshold=threshold,
                cumulative_value_reached=float(cumulative[selected - 1]),
                kpca_mode="approximate",
                kernel=kpca_config.get("kernel", "rbf"),
                approximation="nystroem",
                nystroem_components=nystroem_components,
                incremental_pca_batch_size=reducer.batch_size,
                max_output_components=max_output_components if max_output_components is not None else "",
                explained_variance_ratio=_json_list(reducer.explained_variance_ratio_[:selected]),
                cumulative_explained_variance=_json_list(cumulative[:selected]),
                notes=(
                    "Approximate KPCA fitted with Nyström kernel features and IncrementalPCA "
                    "inside the training fold."
                ),
            )
            return ReductionFit(
                method,
                reducer,
                selected,
                record,
                metadata={
                    "kernel": kpca_config.get("kernel", "rbf"),
                    "approximation": "nystroem",
                    "nystroem_components": nystroem_components,
                    "incremental_pca_batch_size": reducer.batch_size,
                    "max_output_components": max_output_components,
                },
            )

        if kpca_mode != "exact":
            raise ValueError("dimensionality_reduction.kpca.mode must be either 'exact' or 'approximate'.")

        if not bool(kpca_config.get("allow_full_dataset_exact", False)):
            raise ResourceLimitError(
                "Full-dataset exact KPCA is disabled by default because it requires a dense "
                "training-fold kernel matrix with quadratic memory growth. Use the controlled "
                "subset experiment instead: python src/run_experiments.py --experiment kpca_subset "
                "--sample-size 10000 --sample-seeds 42 123 2025."
            )

        check_resource_requirements(
            method,
            X_train.shape[0],
            expensive_methods=config.get("resource_checks", {}).get("expensive_methods", ["KPCA", "NCA"]),
            max_train_rows=config.get("resource_checks", {}).get("max_train_rows", 50000),
        )
        reducer = KernelPCA(
            n_components=None,
            kernel=kpca_config.get("kernel", "rbf"),
            gamma=kpca_config.get("gamma"),
            n_jobs=-1,
            random_state=random_state,
        )
        reducer.fit(X_train)
        selected, cumulative_reached = _positive_energy_components(reducer.eigenvalues_, threshold)
        positive = np.asarray(reducer.eigenvalues_, dtype=float)
        positive = positive[positive > 0]
        cumulative = np.cumsum(positive) / positive.sum()
        record = _component_record(
            method=method,
            fold=fold,
            retention_strategy="kpca_positive_kernel_eigenvalue_energy",
            selected_components=selected,
            sklearn_estimator="sklearn.decomposition.KernelPCA",
            fit_uses_labels=False,
            selection_uses_labels=False,
            variance_or_eigenvalue_threshold=threshold,
            cumulative_value_reached=cumulative_reached,
            kpca_mode="exact",
            kernel=kpca_config.get("kernel", "rbf"),
            kernel_eigenvalues=_json_list(positive[:selected]),
            cumulative_kernel_eigenvalue_energy=_json_list(cumulative[:selected]),
            notes="Exact KernelPCA fitted on the training fold; only retained kernel components are transformed downstream.",
        )
        _retain_kernel_pca_components(reducer, selected)
        return ReductionFit(
            method,
            reducer,
            selected,
            record,
            metadata={"kernel": kpca_config.get("kernel", "rbf")},
        )

    if method in {"ICA", "NCA"}:
        if method == "NCA":
            check_resource_requirements(
                method,
                X_train.shape[0],
                expensive_methods=config.get("resource_checks", {}).get("expensive_methods", ["KPCA", "NCA"]),
                max_train_rows=config.get("resource_checks", {}).get("max_train_rows", 50000),
            )

        selected, score, candidates, inner_splits, scores_by_candidate = _select_components_by_inner_validation(
            method,
            X_train,
            y_train,
            config,
        )
        reducer = _build_fixed_component_reducer(method, selected, config)
        _fit_fixed_component_reducer(reducer, method, X_train, y_train)

        metric = _metric_name(config)
        record = _component_record(
            method=method,
            fold=fold,
            retention_strategy=f"{method.lower()}_inner_validation_component_selection",
            selected_components=selected,
            candidate_components=json.dumps(candidates),
            validation_scores_by_candidate=_json_candidate_scores(scores_by_candidate),
            sklearn_estimator=(
                "sklearn.decomposition.FastICA"
                if method == "ICA"
                else "sklearn.neighbors.NeighborhoodComponentsAnalysis"
            ),
            fit_uses_labels=method == "NCA",
            selection_uses_labels=True,
            selection_metric=metric,
            selection_score=score,
            inner_cv_splits=inner_splits,
            inner_cv_metric=metric,
            best_inner_cv_score=score,
            max_iter=(
                dr_config.get("ica", {}).get("max_iter", 1000)
                if method == "ICA"
                else dr_config.get("nca", {}).get("max_iter", 100)
            ),
            tol=(
                dr_config.get("ica", {}).get("tol", 0.0001)
                if method == "ICA"
                else dr_config.get("nca", {}).get("tol", 0.0001)
            ),
            notes="Selected using inner validation within the outer training fold only.",
        )
        return ReductionFit(method, reducer, selected, record)

    raise ValueError(f"Unhandled dimensionality-reduction method: {method}")


def resource_limited_record(method: str, message: str, *, fold: int | str = "not_run") -> dict[str, Any]:
    """Build a component-selection record for a method blocked by resources."""
    return _component_record(
        method=normalize_method_name(method),
        fold=fold,
        retention_strategy="resource_check",
        selected_components=None,
        status=STATUS_RESOURCE_LIMITED,
        resource_message=message,
        notes="Method was not run; no sampling or approximation was applied.",
    )
