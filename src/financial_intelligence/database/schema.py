"""SQLite schema inspector for grounding natural-language-to-SQL generation."""

from __future__ import annotations

from pathlib import Path

from financial_intelligence.database.connection import get_readonly_connection


def get_database_schema(db_path: Path) -> dict[str, list[dict[str, str]]]:
    """Return {table_name: [{name, type}, ...]} for all user tables."""
    schema: dict[str, list[dict[str, str]]] = {}
    with get_readonly_connection(db_path) as conn:
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        for row in tables:
            tname = row["name"]
            cols = conn.execute(f'PRAGMA table_info("{tname}")').fetchall()
            schema[tname] = [{"name": c["name"], "type": c["type"]} for c in cols]
    return schema


def format_schema_text(db_path: Path) -> str:
    """Format database schema as concise text for LLM prompts."""
    schema = get_database_schema(db_path)
    lines = ["SQLite Olist Database Schema:"]
    for table, cols in schema.items():
        col_str = ", ".join(f"{c['name']} ({c['type']})" for c in cols)
        lines.append(f"- {table}: {col_str}")
    lines.append(
        "Relationships: orders.customer_id -> customers.customer_id; "
        "order_items.order_id -> orders.order_id; order_items.seller_id -> sellers.seller_id; "
        "order_items.product_id -> products.product_id; order_payments.order_id -> orders.order_id; "
        "order_reviews.order_id -> orders.order_id; "
        "products.product_category_name -> category_translation.product_category_name."
    )
    return "\n".join(lines)
