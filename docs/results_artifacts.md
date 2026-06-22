# Results Artifacts

Generated lightweight results are committed in `results/`. This includes metrics, figures, sample-index traces, and reduced-export metadata. Large reduced CSV exports under `results/reduced/` are intentionally ignored because they are too large for reliable GitHub upload.

## Metrics

Full-dataset metrics are stored in:

```text
results/metrics/
```

Key files:

```text
results/metrics/summary_results.csv
results/metrics/component_selection.csv
results/metrics/<METHOD>_per_fold_results.csv
results/metrics/<METHOD>_summary_results.csv
```

Current full-dataset summary:

| Method | Accuracy | Precision | Recall | F1 | MCC |
| --- | ---: | ---: | ---: | ---: | ---: |
| PCA | 0.9969 | 0.9975 | 0.9963 | 0.9969 | 0.9937 |
| ICA | 0.9987 | 0.9991 | 0.9983 | 0.9987 | 0.9974 |
| LDA | 0.5751 | 0.5753 | 0.5738 | 0.5746 | 0.1502 |
| NPCA | 0.9981 | 0.9985 | 0.9977 | 0.9981 | 0.9962 |

Values are means across the 5 outer stratified folds.

## Controlled Subset Metrics

KPCA subset metrics are stored in:

```text
results/metrics/kpca_subset/
```

Across-seed summary:

| Method | Accuracy | F1 | MCC |
| --- | ---: | ---: | ---: |
| PCA | 0.8192 | 0.8136 | 0.6397 |
| KPCA | 0.7588 | 0.7484 | 0.5197 |

NCA subset metrics are stored in:

```text
results/metrics/nca_subset/
```

Across-seed summary:

| Method | Accuracy | F1 | MCC |
| --- | ---: | ---: | ---: |
| PCA | 0.8192 | 0.8136 | 0.6397 |
| NCA | 0.9286 | 0.9283 | 0.8574 |

Subset values are means across the seed-level summary rows for seeds `42`, `123`, and `2025`.

## Figures

Full-dataset figures:

```text
results/figures/confusion_matrices/
results/figures/roc_curves/
```

Subset figures:

```text
results/figures/kpca_subset/
results/figures/nca_subset/
```

Confusion matrices are aggregated across out-of-fold predictions for a run. ROC curves are built from out-of-fold predicted probabilities.

## Sample Index Traces

Subset sample traces are stored in:

```text
results/samples/kpca_subset_indices/
results/samples/nca_subset_indices/
```

Each CSV records sample order, sample seed, sample size, row position, original index, and class label. These files make the controlled subset experiments reproducible.

## Reduced Export Metadata

Reduced-export metadata is stored in:

```text
results/reduced/
```

The committed metadata currently covers:

```text
ICA
LDA
PCA
NPCA
```

Each metadata file follows:

```text
results/reduced/<METHOD>/<METHOD>_full_reduced_metadata.json
```

The corresponding full reduced CSV exports are reporting artifacts fitted after cross-validation. They are not used to compute the cross-validation metrics, and the CSV files are ignored locally by `.gitignore`.
