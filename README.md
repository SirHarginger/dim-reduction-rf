# Dimensionality Reduction with Random Forest

This project compares six dimensionality-reduction methods using a Random Forest classifier on `MEFAR_MID22.csv`.

## Dataset

The raw dataset is expected at:

```text
data/raw/MEFAR_MID22.csv
```

The target column is `class`. Column names are stripped of leading/trailing whitespace during loading, so CSV headers such as ` Delta` become `Delta`.

## Methodology

The fixed workflow is:

```text
MEFAR_MID22.csv
-> leakage-safe k-fold split
-> preprocessing fitted on the training fold only
-> dimensionality reduction fitted on the training fold only
-> Random Forest classifier
-> evaluation
-> comparison of dimensionality-reduction methods
```

Dimensionality-reduction methods compared:

```text
PCA, ICA, LDA, NPCA, KPCA, NCA
```

`NPCA` is operationalized as polynomial nonlinear feature expansion followed by PCA:

```text
PolynomialFeatures(degree=2, include_bias=False) + PCA
```

This is not a neural-network autoencoder.

The project no longer uses a fixed two-component reduction. Each method uses a method-specific component-retention rule:

```text
PCA  -> 95% cumulative explained variance
LDA  -> maximum discriminant dimensions, classes - 1
NPCA -> polynomial expansion followed by PCA at 95% cumulative explained variance
KPCA -> exact kernel PCA using positive kernel eigenvalue energy
ICA  -> inner-validation component selection using MCC
NCA  -> inner-validation component selection using MCC
```

The rationale is documented in `docs/component_retention_rationale.md`, and the method-by-method implementation audit is documented in `docs/method_implementation_audit.md`.

## Leakage Prevention

For every `StratifiedKFold` fold, preprocessing and dimensionality reduction are fitted only on the training fold. The held-out fold is transformed using the fitted training-fold objects. No preprocessing, scaling, encoding, PCA, ICA, LDA, NPCA, KPCA, or NCA is fitted on the full dataset before splitting.

## Installation

```bash
pip install -r requirements.txt
```

## Running

Run all configured methods with either command:

```bash
python src/run_experiments.py
python -m src.run_experiments
```

This is equivalent to:

```bash
python src/run_experiments.py --method all
```

Run a single dimensionality-reduction method with:

```bash
python src/run_experiments.py --method PCA
```

Accepted method names are:

```text
PCA, ICA, LDA, NPCA, KPCA, NCA, all
```

Single-method execution uses the same dataset, target column, preprocessing, Random Forest settings, 5-fold `StratifiedKFold`, random seed, and metrics as the full run. It only controls which dimensionality-reduction method is executed.

By default, `config.yaml` uses the full dataset:

```yaml
experiment:
  max_samples: null
```

`max_samples` is available only as an optional smoke-test/debug setting. Do not use it for the main reported experiment unless explicitly approved.

## VM Workflow

The repository is intended to keep code, configuration, docs, tests, and the raw dataset in GitHub. The raw CSV is tracked with Git LFS because it is larger than GitHub's regular file-size limit. Generated result files remain ignored because they are large and reproducible.

On the VM:

```bash
sudo apt-get update
sudo apt-get install -y git-lfs
git lfs install
git clone <repository-url>
cd dim-reduction-rf
git lfs pull
pip install -r requirements.txt
python src/run_experiments.py --method all
```

If Git LFS is not used, manually copy `MEFAR_MID22.csv` into `data/raw/MEFAR_MID22.csv` before running the experiment.

Download these generated directories after the VM run:

```text
results/metrics
results/figures
```

Full-dataset reduced CSV exports are optional reporting artifacts. They are disabled in the VM-ready default because they require an additional full-dataset fit after cross-validation. Enable `outputs.save_full_reduced_after_cv: true` only when those exports are required.

## KPCA on the Full Dataset

The default VM-ready KPCA configuration uses exact scikit-learn `KernelPCA`:

```yaml
kpca:
  mode: exact
  kernel: rbf
  gamma: null
```

Exact KPCA builds an `n_train x n_train` kernel matrix inside each fold, so it needs a very large high-memory VM for the full dataset. The code still includes an optional Nyström approximation mode for local/debug runs, but the main configuration is exact.

## Computational Safeguard

Exact KPCA and NCA can require very large memory and runtime on 923,298 rows. The default VM-ready configuration sets `resource_checks.max_train_rows: null`, so the full methods are not blocked locally by the safeguard. Set a numeric `max_train_rows` only for local smoke tests or when you intentionally want to prevent expensive exact runs.

## Outputs

Metrics are saved to:

```text
results/metrics/<METHOD>_per_fold_results.csv
results/metrics/<METHOD>_summary_results.csv
results/metrics/summary_results.csv
results/metrics/component_selection.csv
```

The global `summary_results.csv` is updated after each successful method run. If a method already exists in that file, its row is replaced instead of duplicated.

Aggregated confusion matrices are saved to:

```text
results/figures/confusion_matrices/<METHOD>_confusion_matrix.png
```

Out-of-fold ROC curves are saved to:

```text
results/figures/roc_curves/<METHOD>_roc_curve.png
```

Reduced full-dataset exports are saved after cross-validation to:

```text
results/reduced/<METHOD>/<METHOD>_full_reduced.csv
results/reduced/<METHOD>/<METHOD>_full_reduced_metadata.json
```

These full reduced datasets are reporting/export artifacts only. They are not used to compute cross-validation metrics and are saved only when `outputs.save_full_reduced_after_cv: true`.
