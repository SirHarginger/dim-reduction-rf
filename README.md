# Dimensionality Reduction with Random Forest

This project compares dimensionality-reduction methods using a Random Forest classifier on `MEFAR_MID22.csv`.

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

Full-dataset dimensionality-reduction methods compared:

```text
PCA, ICA, LDA, NPCA
```

Exact KPCA and NCA are evaluated separately in controlled stratified-subset experiments because their sklearn implementations require pairwise training-sample computations with quadratic memory growth on the full 923,298-row dataset.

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
ICA  -> inner-validation component selection using MCC
NCA  -> inner-validation component selection using MCC on controlled stratified samples only
KPCA -> exact kernel PCA on controlled 10,000-row stratified samples only
```

The rationale is documented in `docs/component_retention_rationale.md`, and the method-by-method implementation audit is documented in `docs/method_implementation_audit.md`.

## Leakage Prevention

For every `StratifiedKFold` fold, preprocessing and dimensionality reduction are fitted only on the training fold. The held-out fold is transformed using the fitted training-fold objects. No preprocessing, scaling, encoding, PCA, ICA, LDA, NPCA, KPCA, or NCA is fitted before splitting.

## Installation

```bash
pip install -r requirements.txt
```

## Running

Run all configured full-dataset baseline methods with either command:

```bash
python src/run_experiments.py
python -m src.run_experiments
```

This is equivalent to:

```bash
python src/run_experiments.py --experiment full --method all
```

Run a single dimensionality-reduction method with:

```bash
python src/run_experiments.py --method PCA
```

Accepted method names are:

```text
PCA, ICA, LDA, NPCA, KPCA, NCA, all
```

Single-method execution uses the same dataset, target column, preprocessing, Random Forest settings, 5-fold `StratifiedKFold`, random seed, and metrics as the full run. It only controls which dimensionality-reduction method is executed. Full-dataset exact KPCA and NCA are disabled by default; use the controlled subset experiments for those methods.

By default, `config.yaml` uses the full dataset:

```yaml
experiment:
  max_samples: null
```

`max_samples` is available only as an optional smoke-test/debug setting. Do not use it for the main reported experiment unless explicitly approved.

## Setup From GitHub

The repository keeps code, configuration, docs, tests, and the raw dataset in GitHub. The raw CSV is tracked with Git LFS because it is larger than GitHub's regular file-size limit. Generated result files remain ignored because they are large and reproducible.

```bash
git lfs install
git clone <repository-url>
cd dim-reduction-rf
git lfs pull
pip install -r requirements.txt
```

If Git LFS is not used, manually copy `MEFAR_MID22.csv` into `data/raw/MEFAR_MID22.csv` before running any experiment.

## KPCA Controlled Subset Experiment

Exact KPCA requires a dense training-fold kernel matrix, so memory grows quadratically with the number of training samples. Full-dataset exact KPCA is therefore disabled by default. KPCA is evaluated on reproducible stratified 10,000-row samples instead.

For a fair same-data comparison, PCA is rerun on each exact same sampled dataset. Full-dataset PCA remains the main baseline result; subset PCA is only the control comparison for subset KPCA.

Run the controlled subset experiment with:

```bash
python src/run_experiments.py --experiment kpca_subset --sample-size 10000 --sample-seeds 42 123 2025
```

For each sample seed, the code saves the sampled row positions and original indices, then runs both PCA-RF and exact KPCA-RF using the same 5-fold `StratifiedKFold` setup.

## NCA Controlled Subset Experiment

Sklearn NCA also uses pairwise training-sample computations during optimization. On the full dataset this can require hundreds of GB of memory, so full-dataset NCA is disabled by default. NCA is evaluated on reproducible stratified 10,000-row samples instead.

For a fair same-data comparison, PCA is rerun on each exact same sampled dataset. Full-dataset PCA remains the main baseline result; subset PCA is only the control comparison for subset NCA.

Run the controlled NCA subset experiment with:

```bash
python src/run_experiments.py --experiment nca_subset --sample-size 10000 --sample-seeds 42 123 2025
```

For each sample seed, the code saves the sampled row positions and original indices, then runs both PCA-RF and NCA-RF using the same 5-fold `StratifiedKFold` setup.

## Computational Safeguard

Exact KPCA and NCA are guarded against accidental full-dataset runs. The default configuration does not include either method in the full-dataset `all` run, and direct full-dataset execution is blocked with guidance to use the controlled subset runner.

## Outputs

Metrics are saved to:

```text
results/metrics/<METHOD>_per_fold_results.csv
results/metrics/<METHOD>_summary_results.csv
results/metrics/summary_results.csv
results/metrics/component_selection.csv
```

KPCA subset metrics are saved to:

```text
results/metrics/kpca_subset/
```

NCA subset metrics are saved to:

```text
results/metrics/nca_subset/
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

KPCA subset figures are saved to:

```text
results/figures/kpca_subset/
```

NCA subset figures are saved to:

```text
results/figures/nca_subset/
```

KPCA subset sample indices are saved to:

```text
results/samples/kpca_subset_indices/
```

NCA subset sample indices are saved to:

```text
results/samples/nca_subset_indices/
```

Reduced full-dataset exports are saved after cross-validation to:

```text
results/reduced/<METHOD>/<METHOD>_full_reduced.csv
results/reduced/<METHOD>/<METHOD>_full_reduced_metadata.json
```

These full reduced datasets are reporting/export artifacts only. They are not used to compute cross-validation metrics and are saved only when `outputs.save_full_reduced_after_cv: true`.
