# Method Implementation Audit

This audit records how each dimensionality-reduction method is implemented for the VM-ready full experiment. The cross-validation pipeline fits preprocessing, component selection, dimensionality reduction, and Random Forest only inside each training fold.

| Method | Implementation | Reducer uses labels? | Component-retention rule | Publication-grade note |
|---|---|---:|---|---|
| PCA | `sklearn.decomposition.PCA` | No | Retain enough components to reach 95% cumulative explained variance. | Standard unsupervised PCA retention rule. |
| ICA | `sklearn.decomposition.FastICA` | No | Select `n_components` by nested inner-CV MCC, then refit FastICA on the outer training fold. | ICA has no PCA-like variance ordering, so nested classifier-based component selection is recorded. |
| LDA | `sklearn.discriminant_analysis.LinearDiscriminantAnalysis` | Yes | Use `min(n_classes - 1, n_features)`. For this binary dataset, that is 1 component. | Standard supervised LDA dimensional limit; labels are used only from the training fold. |
| NPCA | `sklearn.preprocessing.PolynomialFeatures` followed by `sklearn.decomposition.PCA` | No | Expand polynomial features, then retain enough PCA components to reach 95% cumulative variance in the expanded space. | This is explicitly an operational polynomial-PCA definition of nonlinear PCA, not an autoencoder. |
| KPCA | `sklearn.decomposition.KernelPCA` | No | Fit exact kernel PCA, retain enough positive kernel-eigenvalue mass to reach 95%, and transform only retained components downstream. | Exact KPCA is methodologically clean but memory-heavy because of the training-fold kernel matrix. |
| NCA | `sklearn.neighbors.NeighborhoodComponentsAnalysis` | Yes | Select `n_components` by nested inner-CV MCC, then refit NCA on the outer training fold. | Standard supervised NCA; labels are used only from training folds, and selection history is recorded. |

## Traceability Outputs

`results/metrics/component_selection.csv` records the selected component count, retention rule, estimator identity, label-use flags, thresholds, and inner-validation candidate scores where applicable.

## Important Scope Note

The method implementations are leakage-safe at the row-wise cross-validation level. If the final publication claim is meant to generalize across subjects, sessions, or contiguous time blocks, the split strategy should also be defended separately with an appropriate grouped or blocked validation design.
