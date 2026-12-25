"""Natural-language-to-SQL and safe read-only SQL execution tool."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from financial_intelligence.database.query_executor import execute_readonly_sql
from financial_intelligence.database.schema import format_schema_text
from financial_intelligence.llm.client import LLMClient
from financial_intelligence.utils.exceptions import QueryExecutionError, UnsafeSQLError


def _heuristic_sql_fallback(question: str) -> str:
    """Deterministic SQL templates for common analytical questions when LLM is offline."""
    q = question.lower()
    seller_match = re.search(r"\b(seller_\d{3}|[a-f0-9]{32})\b", q)

    if ("highest" in q or "top" in q) and ("revenue" in q or "sales" in q):
        return (
            "SELECT oi.seller_id, COUNT(DISTINCT oi.order_id) AS total_orders, "
            "ROUND(SUM(oi.price + oi.freight_value), 2) AS total_revenue "
            "FROM order_items oi GROUP BY oi.seller_id ORDER BY total_revenue DESC LIMIT 10"
        )
    if "cancel" in q or "risk" in q or seller_match:
        if seller_match:
            sid = seller_match.group(1)
            return (
                "SELECT o.order_status, COUNT(*) AS order_count, "
                "ROUND(AVG(r.review_score), 2) AS avg_review_score "
                "FROM orders o "
                "JOIN order_items oi ON o.order_id = oi.order_id "
                "LEFT JOIN order_reviews r ON o.order_id = r.order_id "
                f"WHERE oi.seller_id = '{sid}' "
                "GROUP BY o.order_status ORDER BY order_count DESC LIMIT 20"
            )
        return (
            "SELECT oi.seller_id, COUNT(DISTINCT o.order_id) AS total_orders, "
            "SUM(CASE WHEN o.order_status IN ('canceled', 'unavailable') THEN 1 ELSE 0 END) AS risky_orders, "
            "ROUND(AVG(r.review_score), 2) AS avg_review_score "
            "FROM orders o "
            "JOIN order_items oi ON o.order_id = oi.order_id "
            "LEFT JOIN order_reviews r ON o.order_id = r.order_id "
            "GROUP BY oi.seller_id "
            "ORDER BY risky_orders DESC, avg_review_score ASC LIMIT 10"
        )
    if "payment" in q:
        return (
            "SELECT payment_type, COUNT(*) AS tx_count, "
            "ROUND(AVG(payment_value), 2) AS avg_value, "
            "ROUND(AVG(payment_installments), 2) AS avg_installments "
            "FROM order_payments GROUP BY payment_type ORDER BY tx_count DESC LIMIT 10"
        )
    return (
        "SELECT order_status, COUNT(*) AS order_count "
        "FROM orders GROUP BY order_status ORDER BY order_count DESC LIMIT 10"
    )


def generate_sql_for_question(question: str, db_path: Path, llm: LLMClient) -> str:
    if llm.provider == "local_fallback":
        return _heuristic_sql_fallback(question)

    schema_text = format_schema_text(db_path)
    system = (
        "You are a SQLite SQL expert. Return ONLY a single valid read-only SELECT query "
        "using the provided schema. Never use INSERT, UPDATE, DELETE, DROP, or PRAGMA."
    )
    user = f"{schema_text}\n\nQuestion: {question}\nSQL:"
    raw_sql = llm.generate(system, user)
    match = re.search(r"(?:SELECT|WITH)\b.*", raw_sql, flags=re.IGNORECASE | re.DOTALL)
    return match.group(0).strip() if match else _heuristic_sql_fallback(question)


def run_sql_tool(
    question: str,
    db_path: Path,
    llm: LLMClient,
    explicit_sql: str | None = None,
    max_rows: int = 100,
) -> dict[str, Any]:
    sql = explicit_sql or generate_sql_for_question(question, db_path, llm)
    try:
        res = execute_readonly_sql(db_path, sql, max_rows=max_rows)
        return {
            "tool": "sql_tool",
            "success": True,
            "sql": res.sql,
            "columns": res.columns,
            "rows": res.rows,
            "row_count": res.row_count,
            "execution_ms": res.execution_ms,
        }
    except (UnsafeSQLError, QueryExecutionError) as exc:
        return {
            "tool": "sql_tool",
            "success": False,
            "sql": sql,
            "error": str(exc),
        }
