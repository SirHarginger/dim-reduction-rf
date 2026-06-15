# Final Results Summary

## Overview

To be completed after the approved experiment is run.

## Dataset

Dataset: `data/raw/MEFAR_MID22.csv`

Target column: `class`

## Methodology

Full dataset -> leakage-safe k-fold split -> fold-wise preprocessing -> fold-wise dimensionality reduction -> Random Forest classifier -> evaluation -> comparison of dimensionality-reduction methods.

## Leakage Prevention

Preprocessing and dimensionality reduction are fitted only on each training fold. The held-out fold is transformed using the fitted training-fold objects.

## Dimensionality Reduction Methods Compared

- Principal Component Analysis (PCA)
- Independent Component Analysis (ICA)
- Linear Discriminant Analysis (LDA)
- Nonlinear Principal Component Analysis (NPCA), operationalized as polynomial feature expansion followed by PCA
- Kernel Principal Component Analysis (KPCA)
- Neighborhood Components Analysis (NCA)

## Component Retention

The project does not use a fixed two-component reduction. Each method uses its documented method-specific retention rule. See `docs/component_retention_rationale.md`.

## Random Forest Classifier

The classifier is `RandomForestClassifier`.

## Evaluation Metrics

- Confusion matrix
- Accuracy
- Precision
- Recall
- F1-score
- Matthews correlation coefficient
- ROC curve and AUC

## Results Summary

Do not complete this section until the experiment has been run.

## Conclusion

Do not complete this section until final results are available.
