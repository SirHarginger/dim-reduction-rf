# Final Results Summary

## Overview

This project evaluates dimensionality-reduction methods followed by a Random Forest classifier on `MEFAR_MID22.csv`. The pipeline is leakage-safe at the row-wise cross-validation level: preprocessing, component selection, and dimensionality reduction are fitted only on each training fold before transforming the held-out fold.

## Dataset

Dataset: `data/raw/MEFAR_MID22.csv`

Target column: `class`

## Experiment Setup

The full-dataset experiment uses 5-fold `StratifiedKFold` with `shuffle=True` and `random_state=42`. The configured full-dataset methods are `PCA`, `ICA`, `LDA`, and `NPCA`.

Exact `KPCA` and `NCA` are evaluated separately on reproducible 10,000-row stratified subsets with sample seeds `42`, `123`, and `2025`. For each subset seed, `PCA` is rerun on the same sampled rows as the control comparison.

## Full-Dataset Results

| Method | Accuracy | Precision | Recall | F1 | MCC |
| --- | ---: | ---: | ---: | ---: | ---: |
| PCA | 0.9969 | 0.9975 | 0.9963 | 0.9969 | 0.9937 |
| ICA | 0.9987 | 0.9991 | 0.9983 | 0.9987 | 0.9974 |
| LDA | 0.5751 | 0.5753 | 0.5738 | 0.5746 | 0.1502 |
| NPCA | 0.9981 | 0.9985 | 0.9977 | 0.9981 | 0.9962 |

Values are means across the 5 outer folds. The complete per-fold values and standard deviations are in `results/metrics/`.

## Controlled KPCA Subset Results

| Method | Accuracy | F1 | MCC |
| --- | ---: | ---: | ---: |
| PCA | 0.8192 | 0.8136 | 0.6397 |
| KPCA | 0.7588 | 0.7484 | 0.5197 |

Values are across-seed means from `results/metrics/kpca_subset/kpca_subset_across_seed_summary.csv`.

## Controlled NCA Subset Results

| Method | Accuracy | F1 | MCC |
| --- | ---: | ---: | ---: |
| PCA | 0.8192 | 0.8136 | 0.6397 |
| NCA | 0.9286 | 0.9283 | 0.8574 |

Values are across-seed means from `results/metrics/nca_subset/nca_subset_across_seed_summary.csv`.

## Interpretation

Among the full-dataset methods, `ICA` has the strongest reported mean performance, followed closely by `NPCA` and `PCA`. `LDA` performs substantially worse on this dataset under the current one-component binary-class constraint.

On controlled 10,000-row subsets, exact `KPCA` underperforms the same-sample `PCA` control, while `NCA` substantially improves over the same-sample `PCA` control.

## Traceability

Component-retention decisions are recorded in:

```text
results/metrics/component_selection.csv
results/metrics/kpca_subset/**/component_selection.csv
results/metrics/nca_subset/**/component_selection.csv
```

Figures are stored in:

```text
results/figures/
```

Sample index traces for subset reproducibility are stored in:

```text
results/samples/
```

Reduced-export metadata is stored in:

```text
results/reduced/
```

The full reduced CSV exports are ignored because they are large reporting artifacts and were not used to compute the cross-validation metrics.
