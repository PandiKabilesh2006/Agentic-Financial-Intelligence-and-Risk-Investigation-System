"""Preprocessing utilities for Olist SQLite loading and IEEE-CIS Parquet preparation."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from financial_intelligence.utils.helpers import ensure_dir
from financial_intelligence.utils.logger import get_logger

logger = get_logger(__name__)


def clean_olist_tables(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Basic cleaning and type normalization for Olist tables."""
    cleaned: dict[str, pd.DataFrame] = {}
    for name, df in tables.items():
        copy = df.copy()
        copy = copy.drop_duplicates()
        if "review_comment_message" in copy.columns:
            copy["review_comment_message"] = copy["review_comment_message"].fillna("")
        if "product_category_name" in copy.columns:
            copy["product_category_name"] = copy["product_category_name"].fillna("unknown")
        cleaned[name] = copy
    return cleaned


def save_olist_to_sqlite(tables: dict[str, pd.DataFrame], db_path: Path) -> Path:
    """Persist cleaned Olist tables into SQLite with useful indexes."""
    ensure_dir(db_path.parent)
    if db_path.exists():
        db_path.unlink()

    with sqlite3.connect(db_path) as conn:
        for table_name, df in tables.items():
            df.to_sql(table_name, conn, if_exists="replace", index=False)

        index_statements = [
            "CREATE INDEX IF NOT EXISTS idx_orders_customer ON orders(customer_id)",
            "CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(order_status)",
            "CREATE INDEX IF NOT EXISTS idx_items_order ON order_items(order_id)",
            "CREATE INDEX IF NOT EXISTS idx_items_seller ON order_items(seller_id)",
            "CREATE INDEX IF NOT EXISTS idx_items_product ON order_items(product_id)",
            "CREATE INDEX IF NOT EXISTS idx_payments_order ON order_payments(order_id)",
            "CREATE INDEX IF NOT EXISTS idx_reviews_order ON order_reviews(order_id)",
        ]
        for stmt in index_statements:
            conn.execute(stmt)
        conn.commit()

    logger.info("Saved %d Olist tables to SQLite at %s", len(tables), db_path)
    return db_path


def preprocess_ieee_cis(df: pd.DataFrame, out_path: Path) -> Path:
    """Clean IEEE-CIS features and save to Parquet for fast CPU loading."""
    ensure_dir(out_path.parent)
    proc = df.copy()

    num_cols = proc.select_dtypes(include=["number"]).columns
    cat_cols = proc.select_dtypes(exclude=["number"]).columns

    for col in num_cols:
        if col != "isFraud":
            proc[col] = proc[col].fillna(proc[col].median() if proc[col].notna().any() else 0.0)
    for col in cat_cols:
        proc[col] = proc[col].fillna("missing").astype(str)

    # Derived analytical features
    proc["tx_hour"] = ((proc["TransactionDT"] // 3600) % 24).astype(int)
    proc["tx_day"] = (proc["TransactionDT"] // 86400).astype(int)
    proc["email_match"] = (proc["P_emaildomain"] == proc["R_emaildomain"]).astype(int)

    proc.to_parquet(out_path, index=False)
    logger.info("Saved preprocessed IEEE-CIS (%d rows) to %s", len(proc), out_path)
    return out_path
