"""
Verify that Sanika's Phase 2 classification artifacts exist and are coherent.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

MODELS = {
    "rf": "Random Forest",
    "xgboost": "XGBoost",
    "knn": "KNN Baseline",
}


def require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing required artifact: {path.relative_to(BASE_DIR)}")


def verify_model_artifacts(stem: str, model_name: str) -> None:
    require(OUTPUT_DIR / f"{stem}_metrics.csv")
    require(OUTPUT_DIR / f"{stem}_results.png")
    require(OUTPUT_DIR / f"{stem}_feature_importance.csv")
    require(OUTPUT_DIR / f"{stem}_tuning_results.csv")
    require(OUTPUT_DIR / f"{stem}_classification_report.csv")
    require(OUTPUT_DIR / f"{stem}_confusion_matrix.csv")
    require(OUTPUT_DIR / f"{stem}_bucket_distribution.csv")
    require(OUTPUT_DIR / f"{stem}_run_manifest.json")
    require(MODEL_DIR / f"{stem}_model.pkl")

    metrics = pd.read_csv(OUTPUT_DIR / f"{stem}_metrics.csv")
    if metrics.loc[0, "model"] != model_name:
        raise ValueError(f"Unexpected model name in {stem}_metrics.csv")

    manifest = json.loads((OUTPUT_DIR / f"{stem}_run_manifest.json").read_text(encoding="utf-8"))
    if manifest["model_name"] != model_name:
        raise ValueError(f"Unexpected model name in {stem}_run_manifest.json")


def verify_comparison_table() -> None:
    comparison_path = OUTPUT_DIR / "classification_model_comparison.csv"
    require(comparison_path)
    require(OUTPUT_DIR / "classification_model_comparison.png")
    comparison = pd.read_csv(comparison_path)
    expected = list(MODELS.values())
    actual = comparison["model"].tolist()
    if actual != expected:
        raise ValueError(f"Expected comparison models {expected}, found {actual}")


def main() -> None:
    for stem, model_name in MODELS.items():
        verify_model_artifacts(stem, model_name)

    verify_comparison_table()
    print("Sanika classification artifacts verified successfully.")


if __name__ == "__main__":
    main()
