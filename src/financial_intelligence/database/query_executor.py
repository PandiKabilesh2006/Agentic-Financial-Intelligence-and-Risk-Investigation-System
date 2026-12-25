"""Safe read-only SQLite query executor with row limits and timing."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from financial_intelligence.database.connection import get_readonly_connection
from financial_intelligence.database.query_validator import validate_sql_query
from financial_intelligence.utils.exceptions import QueryExecutionError


class SQLResult(BaseModel):
    sql: str
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    execution_ms: float = 0.0


def execute_readonly_sql(
    db_path: Path, sql: str, max_rows: int = 100, timeout_seconds: float = 5.0
) -> SQLResult:
    """Validate and execute a read-only SQL query against SQLite."""
    safe_sql = validate_sql_query(sql, max_rows=max_rows)
    start = time.perf_counter()
    try:
        with get_readonly_connection(db_path, timeout_seconds=timeout_seconds) as conn:
            cursor = conn.execute(safe_sql)
            fetched = cursor.fetchmany(max_rows)
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            rows = [dict(zip(columns, tuple(row))) for row in fetched]
    except Exception as exc:
        raise QueryExecutionError(f"SQL execution failed: {exc}") from exc

    elapsed = (time.perf_counter() - start) * 1000
    return SQLResult(
        sql=safe_sql,
        columns=columns,
        rows=rows,
        row_count=len(rows),
        execution_ms=round(elapsed, 2),
    )
