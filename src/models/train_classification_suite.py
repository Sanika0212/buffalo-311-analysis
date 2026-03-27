"""
Run Sanika's full Phase 2 classification suite in sequence.

This helper is useful for regenerating the shared comparison table and all
report-facing artifacts with one command.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_SCRIPTS = [
    "train_rf.py",
    "train_xgboost.py",
    "train_knn_baseline.py",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full Buffalo 311 classification suite.")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional cap on rows used per model.")
    parser.add_argument("--tuning-iter", type=int, default=None, help="Optional override for RandomizedSearchCV iterations.")
    return parser.parse_args()


def build_command(script_name: str, args: argparse.Namespace) -> list[str]:
    command = [sys.executable, str(SCRIPT_DIR / script_name)]
    if args.max_rows is not None:
        command.extend(["--max-rows", str(args.max_rows)])
    if args.tuning_iter is not None:
        command.extend(["--tuning-iter", str(args.tuning_iter)])
    return command


def main() -> None:
    args = parse_args()
    for script_name in MODEL_SCRIPTS:
        command = build_command(script_name, args)
        print(f"\nRunning {' '.join(command)}")
        subprocess.run(command, check=True)

    print("\nClassification suite completed.")


if __name__ == "__main__":
    main()
