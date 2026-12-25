"""Strict read-only SQL query validator."""

from __future__ import annotations

import re

import sqlparse

from financial_intelligence.utils.exceptions import UnsafeSQLError

FORBIDDEN_KEYWORDS = {
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "REPLACE",
    "TRUNCATE",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "VACUUM",
    "REINDEX",
    "GRANT",
    "REVOKE",
    "BEGIN",
    "COMMIT",
    "ROLLBACK",
}


def validate_sql_query(sql: str, max_rows: int = 100) -> str:
    """Validate that SQL is a single read-only SELECT/WITH query and enforce a LIMIT."""
    if not sql or not sql.strip():
        raise UnsafeSQLError("SQL query cannot be empty.")

    cleaned = sql.strip()
    # Strip markdown code fences if present
    cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    parsed = sqlparse.parse(cleaned)
    non_empty = [stmt for stmt in parsed if stmt.tokens and str(stmt).strip().strip(";")]
    if len(non_empty) != 1:
        raise UnsafeSQLError("Exactly one SQL statement is allowed.")

    stmt = non_empty[0]
    first_token = next(
        (t for t in stmt.tokens if not t.is_whitespace and t.ttype not in sqlparse.tokens.Comment),
        None,
    )
    if first_token is None:
        raise UnsafeSQLError("Invalid SQL statement.")

    stmt_type = stmt.get_type()
    first_upper = str(first_token).strip().upper()
    if stmt_type != "SELECT" and first_upper not in {"SELECT", "WITH"}:
        raise UnsafeSQLError(f"Only SELECT/WITH queries are allowed, got: {stmt_type or first_upper}")

    upper_sql = re.sub(r"'[^']*'", "''", cleaned).upper()
    for kw in FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{kw}\b", upper_sql):
            raise UnsafeSQLError(f"Forbidden SQL keyword detected: {kw}")

    if "SQLITE_MASTER" in upper_sql and "PRAGMA" in upper_sql:
        raise UnsafeSQLError("Unauthorized metadata inspection.")

    cleaned_no_semi = cleaned.rstrip("; \n\t")
    if not re.search(r"\bLIMIT\s+\d+\b", cleaned_no_semi, flags=re.IGNORECASE):
        cleaned_no_semi = f"{cleaned_no_semi} LIMIT {max_rows}"

    return cleaned_no_semi
