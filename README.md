# Dimensionality Reduction with Random Forest

This repository compares dimensionality-reduction methods with a Random Forest classifier on the `MEFAR_MID22.csv` dataset. The experiment uses leakage-safe 5-fold stratified cross-validation: preprocessing and dimensionality reduction are fitted only on each training fold, then applied to that fold's held-out data.

The full-dataset experiment compares `PCA`, `ICA`, `LDA`, and `NPCA`. Exact `KPCA` and `NCA` are run as controlled 10,000-row stratified-subset experiments because their scikit-learn implementations require pairwise training-sample computations that are not practical on the full dataset.

Generated result artifacts are part of this repository. Lightweight metrics, figures, sample indices, and reduced-export metadata are committed. Large reduced CSV exports under `results/reduced/` are ignored because they are too large for reliable GitHub upload; regenerate them locally when needed. The raw dataset is tracked with Git LFS.

## Repository Structure

```text
config.yaml                 Experiment configuration
data/raw/                   Raw MEFAR dataset, tracked with Git LFS
docs/                       Detailed methodology, run, and artifact notes
notebooks/                  Exploration and result-analysis notebooks
reports/                    Presentation-ready result summary
results/                    Committed metrics, figures, samples, and exports
src/                        Experiment pipeline and helpers
tests/                      Pytest coverage for data, preprocessing, and pipeline logic
```

## Setup

```bash
git lfs install
git clone <repository-url>
cd dim-reduction-rf
git lfs pull
pip install -r requirements.txt
```

If the repository is already cloned, run:

```bash
git lfs pull
pip install -r requirements.txt
```

## Run Commands

Run the default full-dataset experiment:

```bash
python src/run_experiments.py
```

Run one full-dataset method:

```bash
python src/run_experiments.py --method PCA
python src/run_experiments.py --method ICA
python src/run_experiments.py --method LDA
python src/run_experiments.py --method NPCA
```

Run the controlled exact KPCA subset experiment:

```bash
python src/run_experiments.py --experiment kpca_subset --sample-size 10000 --sample-seeds 42 123 2025
```

Run the controlled NCA subset experiment:

```bash
python src/run_experiments.py --experiment nca_subset --sample-size 10000 --sample-seeds 42 123 2025
```

Run tests:

```bash
pytest
```

## Documentation

- `docs/running_experiments.md` explains the run commands and output paths.
- `docs/results_artifacts.md` explains the committed `results/` directory.
- `docs/component_retention_rationale.md` documents the method-specific component rules.
- `docs/method_implementation_audit.md` maps each method to the implementation in `src/`.
- `reports/final_results_summary.md` summarizes the committed experiment results.
