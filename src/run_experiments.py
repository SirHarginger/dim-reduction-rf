"""Command-line entry point for the DR-RF experiment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loader import load_features_and_target
from src.dimensionality_reduction import DR_METHODS
from src.pipeline import ResourceLimitError, load_config, run_selected_experiments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run dimensionality-reduction + Random Forest experiments.")
    parser.add_argument("--config", default="config.yaml", help="Path to the YAML configuration file.")
    parser.add_argument(
        "--method",
        default="all",
        choices=[*DR_METHODS, "all"],
        help="Dimensionality-reduction method to run. Default: all.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    data_config = config["data"]
    X, y = load_features_and_target(
        data_config["raw_path"],
        data_config["target_column"],
        data_config.get("drop_columns", []),
    )

    try:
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

    print(f"\nSaved metrics to: {config['outputs']['metrics_dir']}")
    print(f"Saved figures to: {config['outputs']['figures_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
