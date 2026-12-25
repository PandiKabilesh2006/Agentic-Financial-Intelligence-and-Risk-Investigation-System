from pathlib import Path

from financial_intelligence.ingestion.data_loader import (
    generate_synthetic_ieee_data,
    generate_synthetic_olist_tables,
)
from financial_intelligence.ingestion.document_loader import load_documents_from_dir
from financial_intelligence.ingestion.preprocessing import (
    clean_olist_tables,
    preprocess_ieee_cis,
    save_olist_to_sqlite,
)


def test_synthetic_olist_and_sqlite(tmp_path: Path) -> None:
    tables = clean_olist_tables(generate_synthetic_olist_tables())
    assert set(tables.keys()) >= {"customers", "orders", "order_items", "order_payments", "order_reviews", "sellers"}
    db_path = save_olist_to_sqlite(tables, tmp_path / "olist.db")
    assert db_path.exists()


def test_synthetic_ieee_preprocess(tmp_path: Path) -> None:
    df = generate_synthetic_ieee_data(n_rows=200)
    out = preprocess_ieee_cis(df, tmp_path / "ieee.parquet")
    assert out.exists()


def test_load_documents() -> None:
    docs = load_documents_from_dir(Path("data/raw/documents"))
    assert len(docs) >= 8
    assert all(d.doc_id and d.content for d in docs)
