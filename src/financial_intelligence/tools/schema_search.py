"""Database schema search tool."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from financial_intelligence.database.schema import format_schema_text, get_database_schema


def run_schema_search(db_path: Path) -> dict[str, Any]:
    return {
        "tool": "schema_search",
        "schema_text": format_schema_text(db_path),
        "tables": list(get_database_schema(db_path).keys()),
    }
