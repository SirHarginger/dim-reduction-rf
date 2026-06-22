# Running Experiments

This guide mirrors the current command-line interface in `src/run_experiments.py` and the defaults in `config.yaml`.

## Inputs

The configured raw dataset path is:

```text
data/raw/MEFAR_MID22.csv
```

The target column is:

```text
class
```

`data_loader.load_csv` strips whitespace from CSV headers before splitting predictors and target labels.

## Environment Setup

```bash
git lfs install
git lfs pull
pip install -r requirements.txt
```

The project dependencies are listed in `requirements.txt`.

## Default Full-Dataset Run

```bash
python src/run_experiments.py
```

This is equivalent to:

```bash
python src/run_experiments.py --experiment full --method all
```

With the current `config.yaml`, the full-dataset `all` run executes:

```text
PCA, ICA, LDA, NPCA
```

The full run uses 5-fold `StratifiedKFold` with `shuffle=True` and `random_state=42`.

## Single Full-Dataset Method

```bash
python src/run_experiments.py --method PCA
python src/run_experiments.py --method ICA
python src/run_experiments.py --method LDA
python src/run_experiments.py --method NPCA
```

The command-line parser accepts `PCA`, `ICA`, `LDA`, `NPCA`, `KPCA`, `NCA`, and `all`, but direct full-dataset `KPCA` and `NCA` runs are blocked with guidance to use the controlled subset experiments.

## Controlled KPCA Subset Experiment

```bash
python src/run_experiments.py --experiment kpca_subset --sample-size 10000 --sample-seeds 42 123 2025
```

For each seed, the pipeline creates one reproducible stratified 10,000-row sample, saves the sampled row positions, and runs both `PCA` and exact `KPCA` on that same sample. The `--method` flag is ignored for this experiment.

## Controlled NCA Subset Experiment

```bash
python src/run_experiments.py --experiment nca_subset --sample-size 10000 --sample-seeds 42 123 2025
```

For each seed, the pipeline creates one reproducible stratified 10,000-row sample, saves the sampled row positions, and runs both `PCA` and `NCA` on that same sample. The `--method` flag is ignored for this experiment.

## Smoke-Test Sampling

`config.yaml` includes:

```yaml
experiment:
  max_samples: null
```

Keep this as `null` for reported full-dataset experiments. It can be changed only for local smoke tests or debugging when a smaller stratified sample is explicitly desired.

## Output Paths

Full-dataset metrics:

```text
results/metrics/<METHOD>_per_fold_results.csv
results/metrics/<METHOD>_summary_results.csv
results/metrics/summary_results.csv
results/metrics/component_selection.csv
```

Subset metrics:

```text
results/metrics/kpca_subset/
results/metrics/nca_subset/
```

Figures:

```text
results/figures/confusion_matrices/
results/figures/roc_curves/
results/figures/kpca_subset/
results/figures/nca_subset/
```

Sample index traces:

```text
results/samples/kpca_subset_indices/
results/samples/nca_subset_indices/
```

Full reduced exports, when `outputs.save_full_reduced_after_cv: true` is used:

```text
results/reduced/<METHOD>/<METHOD>_full_reduced.csv
results/reduced/<METHOD>/<METHOD>_full_reduced_metadata.json
```

The current configuration sets `save_full_reduced_after_cv: false`. Large reduced CSV exports are ignored by `.gitignore`; keep them local or regenerate them when needed. The lightweight metadata JSON files can remain committed for traceability.

## Tests

```bash
pytest
```

The tests cover data loading, preprocessing, component retention, and pipeline behavior.
