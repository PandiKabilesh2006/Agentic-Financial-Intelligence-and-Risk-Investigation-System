"""Train and save the LightGBM IEEE-CIS fraud detection model."""

from __future__ import annotations

from financial_intelligence.ml.model_loader import train_and_save_fraud_model
from financial_intelligence.utils.config import load_config


def main() -> None:
    cfg = load_config()
    parquet_path = cfg.paths.processed_data_dir / "ieee_cis_processed.parquet"
    train_and_save_fraud_model(parquet_path, cfg.paths.model_artifact_path)


if __name__ == "__main__":
    main()
