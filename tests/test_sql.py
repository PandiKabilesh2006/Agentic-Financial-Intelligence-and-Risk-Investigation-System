from pathlib import Path

import pytest

from financial_intelligence.database.query_executor import execute_readonly_sql
from financial_intelligence.database.query_validator import validate_sql_query
from financial_intelligence.ingestion.data_loader import generate_synthetic_olist_tables
from financial_intelligence.ingestion.preprocessing import clean_olist_tables, save_olist_to_sqlite
from financial_intelligence.utils.exceptions import UnsafeSQLError


@pytest.mark.parametrize(
    "bad_sql",
    [
        "DROP TABLE orders;",
        "DELETE FROM order_items;",
        "INSERT INTO sellers VALUES ('x', 1, 'a', 'b');",
        "UPDATE orders SET order_status = 'delivered';",
        "PRAGMA table_info('orders');",
        "SELECT 1; SELECT 2;",
    ],
)
def test_unsafe_sql_rejected(bad_sql: str) -> None:
    with pytest.raises(UnsafeSQLError):
        validate_sql_query(bad_sql)


def test_safe_sql_execution(tmp_path: Path) -> None:
    tables = clean_olist_tables(generate_synthetic_olist_tables())
    db_path = save_olist_to_sqlite(tables, tmp_path / "olist.db")
    res = execute_readonly_sql(db_path, "SELECT order_status, COUNT(*) AS cnt FROM orders GROUP BY order_status")
    assert res.row_count > 0
    assert "LIMIT" in res.sql.upper()
