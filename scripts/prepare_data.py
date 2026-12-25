"""Prepare Olist SQLite database and preprocessed IEEE-CIS Parquet dataset."""

from __future__ import annotations

from financial_intelligence.ingestion.data_loader import (
    load_ieee_cis_data,
    load_olist_tables,
)
from financial_intelligence.ingestion.preprocessing import (
    clean_olist_tables,
    preprocess_ieee_cis,
    save_olist_to_sqlite,
)
from financial_intelligence.utils.config import load_config
from financial_intelligence.utils.helpers import save_json
from financial_intelligence.utils.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    cfg = load_config()

    olist_tables, olist_source = load_olist_tables(cfg.paths.raw_olist_dir)
    cleaned_olist = clean_olist_tables(olist_tables)
    db_path = save_olist_to_sqlite(cleaned_olist, cfg.paths.sqlite_db_path)

    ieee_df, ieee_source = load_ieee_cis_data(cfg.paths.raw_ieee_dir)
    ieee_parquet = preprocess_ieee_cis(
        ieee_df, cfg.paths.processed_data_dir / "ieee_cis_processed.parquet"
    )

    manifest = {
        "olist_source": olist_source,
        "olist_tables": {k: len(v) for k, v in cleaned_olist.items()},
        "sqlite_db_path": str(db_path),
        "ieee_source": ieee_source,
        "ieee_rows": len(ieee_df),
        "ieee_fraud_rate": float(ieee_df["isFraud"].mean()),
        "ieee_parquet_path": str(ieee_parquet),
    }
    save_json(manifest, cfg.paths.processed_data_dir / "data_manifest.json")
    logger.info("Data preparation complete: %s", manifest)


if __name__ == "__main__":
    main()
