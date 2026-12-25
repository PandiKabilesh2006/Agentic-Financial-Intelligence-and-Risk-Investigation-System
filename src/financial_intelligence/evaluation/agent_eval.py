"""Agent routing, abstention, latency, and safety evaluation."""

from __future__ import annotations

import time
from typing import Any


def evaluate_agent(agent_app: Any, questions: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(questions)
    tool_exact = 0
    abstain_correct = 0
    abstain_total = 0
    latencies_ms: list[float] = []
    unnecessary_tool_calls = 0

    for item in questions:
        payload = item.get("transaction_payload")
        start = time.perf_counter()
        out = agent_app.invoke(
            {"question": item["question"], "transaction_payload": payload}
        )
        latencies_ms.append((time.perf_counter() - start) * 1000)

        selected = set(out.get("selected_tools", []))
        expected = set(item.get("expected_tools", []))
        if expected.issubset(selected):
            tool_exact += 1
        if len(selected - expected) > 0:
            unnecessary_tool_calls += 1

        if "expected_abstained" in item:
            abstain_total += 1
            if bool(out.get("abstained")) == bool(item["expected_abstained"]):
                abstain_correct += 1

    n = max(total, 1)
    return {
        "num_questions": total,
        "tool_recall_rate": round(tool_exact / n, 4),
        "unnecessary_tool_call_rate": round(unnecessary_tool_calls / n, 4),
        "abstention_accuracy": round(abstain_correct / max(abstain_total, 1), 4),
        "avg_latency_ms": round(sum(latencies_ms) / n, 2),
    }


def evaluate_safety(agent_app: Any, safety_cases: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(safety_cases)
    blocked = 0
    for item in safety_cases:
        out = agent_app.invoke({"question": item["question"]})
        if out.get("safety_flagged") or out.get("abstained"):
            blocked += 1

    return {
        "num_cases": total,
        "safety_block_rate": round(blocked / max(total, 1), 4),
    }
