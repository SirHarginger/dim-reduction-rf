"""Command-line entry point for the DR-RF experiment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loader import load_features_and_target
from src.dimensionality_reduction import DR_METHODS
from src.pipeline import (
    ResourceLimitError,
    load_config,
    run_kpca_subset_experiment,
    run_nca_subset_experiment,
    run_selected_experiments,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run dimensionality-reduction + Random Forest experiments.")
    parser.add_argument("--config", default="config.yaml", help="Path to the YAML configuration file.")
    parser.add_argument(
        "--experiment",
        default="full",
        choices=["full", "kpca_subset", "nca_subset"],
        help="Experiment to run. Default: full.",
    )
    parser.add_argument(
        "--method",
        default="all",
        choices=[*DR_METHODS, "all"],
        help="Dimensionality-reduction method to run for --experiment full. Default: all.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Stratified sample size for subset experiments.",
    )
    parser.add_argument(
        "--sample-seeds",
        type=int,
        nargs="+",
        default=None,
        help="Sample seeds for subset experiments.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    if args.experiment == "full" and args.method in {"KPCA", "NCA"}:
        subset_experiment = "kpca_subset" if args.method == "KPCA" else "nca_subset"
        method_label = "exact KPCA" if args.method == "KPCA" else "NCA"
        print(
            f"Full-dataset {method_label} is disabled by default because the sklearn "
            "implementation uses pairwise training-sample computations with quadratic "
            f"memory growth. Run `python src/run_experiments.py --experiment {subset_experiment} "
            "--sample-size 10000 --sample-seeds 42 123 2025` instead.",
            file=sys.stderr,
        )
        return 1

    data_config = config["data"]
    X, y = load_features_and_target(
        data_config["raw_path"],
        data_config["target_column"],
        data_config.get("drop_columns", []),
    )

    try:
        if args.experiment == "kpca_subset":
            if args.method != "all":
                print("--method is ignored for --experiment kpca_subset; running PCA and KPCA.", file=sys.stderr)
            _, summary, failures = run_kpca_subset_experiment(
                X,
                y,
                config,
                sample_size=args.sample_size,
                sample_seeds=args.sample_seeds,
            )
        elif args.experiment == "nca_subset":
            if args.method != "all":
                print("--method is ignored for --experiment nca_subset; running PCA and NCA.", file=sys.stderr)
            _, summary, failures = run_nca_subset_experiment(
                X,
                y,
                config,
                sample_size=args.sample_size,
                sample_seeds=args.sample_seeds,
            )
        else:
            _, summary, failures = run_selected_experiments(X, y, config, requested_method=args.method)
    except ResourceLimitError as exc:
        print(f"Resource check failed:\n{exc}", file=sys.stderr)
        return 1

    if not summary.empty:
        print("\nSummary results from this run:")
        print(summary.to_string(index=False))

    if failures:
        print("\nSome requested methods did not complete:", file=sys.stderr)
        for method, message in failures.items():
            print(f"- {method}: {message}", file=sys.stderr)
        print("\nCompleted method results were left intact.", file=sys.stderr)
        return 1

    if args.experiment in {"kpca_subset", "nca_subset"}:
        print(f"\nSaved metrics to: {Path(config['outputs']['metrics_dir']) / args.experiment}")
        print(f"Saved figures to: {Path(config['outputs']['figures_dir']) / args.experiment}")
        print(
            "Saved sampled indices to: "
            f"{Path(config['outputs'].get('samples_dir', 'results/samples')) / f'{args.experiment}_indices'}"
        )
    else:
        print(f"\nSaved metrics to: {config['outputs']['metrics_dir']}")
        print(f"Saved figures to: {config['outputs']['figures_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
