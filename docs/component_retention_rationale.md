# Component-Retention Rationale

## Why Fixed `n_components=2` Was Removed

The earlier fixed two-component setting was too arbitrary for a comparative study. A two-component projection can be useful for visualization, but this project evaluates classifier performance after dimensionality reduction. Each dimensionality-reduction method has a different mathematical objective, so a single PCA-style fixed component count should not be imposed on all methods.

## Features and Components

Original features are the measured input variables in `MEFAR_MID22.csv`, such as `BVP`, `EDA`, `TEMP`, accelerometer channels, EEG bands, `Attention`, and `Meditation`.

Extracted components are new variables produced by a dimensionality-reduction transform. For example, PCA components are linear combinations of the original predictors. LDA components are discriminant axes. NPCA components in this project are PCA components after polynomial nonlinear expansion.

## Feature Selection and Feature Extraction

Feature selection keeps a subset of the original predictors. Feature extraction creates new derived variables from the original predictors.

This project uses feature extraction through dimensionality-reduction methods. It does not add feature-selection methods.

## Why Retention Rules Are Method-Specific

PCA and NPCA have variance-based component ordering. LDA is constrained by the number of classes. KPCA is based on a kernel eigensystem. ICA and NCA do not provide a native PCA-like explained-variance rule, so their component counts are selected by inner validation using the configured classification metric.

| Method | Component-retention rule | Why defensible |
|---|---|---|
| PCA | Retain enough PCs to explain 95% cumulative variance | PCA components are ordered by explained variance, and sklearn supports fractional `n_components` for explained-variance selection. |
| LDA | Use maximum allowed discriminant dimensions: `classes - 1`; for binary data, this is 1 | LDA projects data into a class-separation subspace and is constrained by the number of classes. The reference paper also reduced LDA to 1. |
| NPCA | Polynomial feature expansion followed by PCA retaining 95% variance | This follows the PCA variance-retention principle after nonlinear transformation and must be documented as this project's operational NPCA definition. |
| KPCA | Retain enough kernel principal components to explain 95% of positive kernel eigenvalue mass on controlled stratified subsets | KPCA is nonlinear PCA through a kernel eigensystem, and the exact eigenvalues provide the component-ordering rule. The full dataset is too large for exact KPCA's dense kernel matrix. |
| ICA | Use validation-based component selection | ICA estimates independent components and does not provide a PCA-like cumulative explained-variance ordering. |
| NCA | Use validation-based component selection on controlled stratified subsets | NCA learns a supervised transformation for metric learning; `n_components` controls output dimensionality, but there is no native 95% variance rule. The full dataset is too large for sklearn NCA's pairwise training-sample computations. |

## Final Rule by Method

### PCA

PCA uses:

```python
PCA(n_components=0.95, svd_solver="full")
```

The model is fitted only on the preprocessed outer training fold. The selected number of components, explained-variance ratios, and cumulative explained variance are recorded per fold.

### LDA

LDA uses:

```text
n_components = min(number_of_classes - 1, n_features_after_preprocessing)
```

For this binary dataset, `number_of_classes - 1 = 1`, so LDA uses one discriminant component.

### NPCA

NPCA is operationalized in this project as:

```text
PolynomialFeatures(degree=2, include_bias=False)
-> PCA(n_components=0.95, svd_solver="full")
```

This is not an autoencoder and does not introduce deep learning. Polynomial expansion is fitted on the training fold only, then PCA is fitted on the expanded training fold only.

### KPCA

KPCA uses exact scikit-learn `KernelPCA` only in the controlled subset experiment. Components are retained by positive kernel eigenvalue mass:

```text
selected_components = minimum k such that cumulative positive kernel eigenvalue mass >= 0.95
```

The exact KPCA model is fitted only on each subset outer training fold, then applied to the held-out fold. Full-dataset exact KPCA is disabled by default because it constructs a dense `n_train x n_train` kernel matrix with quadratic memory growth.

### KPCA Subset Control

Exact KPCA is evaluated on stratified 10,000-row samples with seeds 42, 123, and 2025. The sampled row positions and original indices are saved for reproducibility. PCA is rerun on each exact same sample so the PCA-vs-KPCA comparison is controlled by the same data, folds, preprocessing, Random Forest settings, and metrics. Full-dataset PCA remains the main baseline result; subset PCA is the fair control for subset KPCA.

### ICA

ICA uses inner validation inside the outer training fold:

```text
candidate_components = 1, 2, ..., min(n_features_after_preprocessing, 17)
```

For each candidate, FastICA is fitted on inner training data, Random Forest is trained on the reduced inner training data, and MCC is evaluated on the inner validation split. The candidate with the best mean inner-validation MCC is selected, then FastICA is refitted on the full outer training fold.

### NCA

NCA uses the same inner-validation principle as ICA. NCA is supervised, so it is fitted with labels from the training split only. Full-dataset NCA is disabled by default because sklearn NCA constructs pairwise training-sample relationships during optimization, which gives quadratic memory growth.

### NCA Subset Control

NCA is evaluated on stratified 10,000-row samples with seeds 42, 123, and 2025. The sampled row positions and original indices are saved for reproducibility. PCA is rerun on each exact same sample so the PCA-vs-NCA comparison is controlled by the same data, folds, preprocessing, Random Forest settings, and metrics. Full-dataset PCA remains the main baseline result; subset PCA is the fair control for subset NCA.

## Leakage Prevention

For every outer cross-validation fold:

```text
1. Split into training and test folds.
2. Fit preprocessing on the training fold only.
3. Transform the test fold with the fitted preprocessing object.
4. Select and fit the dimensionality-reduction method using the training fold only.
5. Transform the test fold with the fitted dimensionality-reduction object.
6. Train Random Forest on the reduced training fold.
7. Evaluate on the reduced test fold.
```

For ICA and NCA, inner validation for component selection is nested inside the outer training fold. The outer test fold is never used to select the component count.

## Full Reduced Dataset Exports

After cross-validation for a method completes, the project can optionally fit that method once on the full dataset and export:

```text
results/reduced/<METHOD>/<METHOD>_full_reduced.csv
results/reduced/<METHOD>/<METHOD>_full_reduced_metadata.json
```

These files are disabled by default because they require an additional full-dataset fit after cross-validation. When enabled, they are reporting/export artifacts only and are not used to compute cross-validation metrics. The metadata states:

```text
This full reduced dataset is a reporting/export artifact only. It was not used to compute cross-validation metrics.
```

## References

1. Reddy, G. T., Reddy, M. P. K., Lakshmanna, K., Kaluri, R., Rajput, D. S., Srivastava, G., & Baker, T. (2020). Analysis of Dimensionality Reduction Techniques on Big Data. IEEE Access, 8, 54776-54788. https://doi.org/10.1109/ACCESS.2020.2980942

2. scikit-learn PCA documentation. https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html

3. scikit-learn LinearDiscriminantAnalysis documentation. https://scikit-learn.org/stable/modules/generated/sklearn.discriminant_analysis.LinearDiscriminantAnalysis.html

4. scikit-learn FastICA documentation. https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.FastICA.html

5. scikit-learn KernelPCA documentation. https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.KernelPCA.html

6. scikit-learn NeighborhoodComponentsAnalysis documentation. https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.NeighborhoodComponentsAnalysis.html

7. Van der Maaten, L., Postma, E., & van den Herik, J. (2009). Dimensionality Reduction: A Comparative Review. TiCC TR 2009-005.
