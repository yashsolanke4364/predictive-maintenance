"""CLI entry point to train, calibrate, and persist the LightGBM failure model."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.core.predictor import DEFAULT_DATA_PATH, DEFAULT_MODEL_PATH, train_and_save_model


def main() -> None:
    """Parse CLI arguments, train the calibrated model, and print evaluation metrics."""
    parser = argparse.ArgumentParser(description="Train calibrated LightGBM failure model.")
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to ai4i2020.csv training dataset.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_MODEL_PATH.parent,
        help="Output directory for model artifact, SHA-256 digest, and metrics.json.",
    )
    args = parser.parse_args()

    out_dir: Path = args.out
    metrics = train_and_save_model(
        data_path=args.data,
        model_path=out_dir / "lgbm_failure.joblib",
        metrics_path=out_dir / "metrics.json",
        sha_path=out_dir / "lgbm_failure.sha256",
    )
    print("Training complete:")
    for key, val in metrics.items():
        if key not in {"features", "reliability_curve"}:
            print(f"  {key}: {val}")


if __name__ == "__main__":
    main()
