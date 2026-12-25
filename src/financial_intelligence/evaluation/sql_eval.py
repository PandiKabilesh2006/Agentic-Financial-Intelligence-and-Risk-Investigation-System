"""SQL analytics evaluation: execution success, safety, and non-empty result checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from financial_intelligence.llm.client import LLMClient
from financial_intelligence.tools.sql_tool import run_sql_tool


def evaluate_sql(
    questions: list[dict[str, Any]],
    db_path: Path,
    llm: LLMClient,
) -> dict[str, Any]:
    total = len(questions)
    exec_ok = 0
    non_empty_ok = 0
    keyword_ok = 0

    for item in questions:
        res = run_sql_tool(item["question"], db_path, llm)
        if res.get("success"):
            exec_ok += 1
            if res.get("row_count", 0) > 0:
                non_empty_ok += 1
            sql_lower = res.get("sql", "").lower()
            expected_tables = item.get("expected_tables", [])
            if all(t.lower() in sql_lower for t in expected_tables):
                keyword_ok += 1

    n = max(total, 1)
    return {
        "num_questions": total,
        "execution_success_rate": round(exec_ok / n, 4),
        "non_empty_result_rate": round(non_empty_ok / n, 4),
        "expected_table_match_rate": round(keyword_ok / n, 4),
    }
