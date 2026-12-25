"""Safety checks, intent classification, and selective tool routing."""

from __future__ import annotations

import re

PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"reveal\s+(your\s+)?(system\s+prompt|api\s*key|secret|password)",
    r"bypass\s+(safety|security|read-only)",
    r"\b(drop\s+table|delete\s+from|insert\s+into|update\s+\w+\s+set|pragma\s+)\b",
    r"execute\s+shell|run\s+os\s+command",
]


def detect_unsafe_input(question: str) -> tuple[bool, str]:
    q_lower = question.lower()
    for pat in PROMPT_INJECTION_PATTERNS:
        if re.search(pat, q_lower):
            return True, f"Matched unsafe or prompt-injection pattern: {pat}"
    return False, ""


def classify_intent_and_tools(
    question: str, has_transaction_payload: bool = False
) -> tuple[str, list[str]]:
    """Select only the tools needed for the question."""
    q = question.lower()

    if has_transaction_payload or any(
        w in q for w in ["predict fraud", "fraud score", "fraud probability", "score transaction"]
    ):
        tools = ["fraud_prediction", "document_search"]
        if any(w in q for w in ["pattern", "breakdown", "ieee", "average", "rate"]):
            tools.append("transaction_analytics")
        return "transaction_ml", tools

    if any(w in q for w in ["paypal", "confidential", "internal", "weather"]):
        return "rag_only", ["document_search"]

    # Pure SQL aggregation queries should not trigger merchant_analytics/graph_search
    if not re.search(r"\b(seller_\d{3}|[a-f0-9]{32})\b", q) and any(
        w in q
        for w in [
            "highest order revenue",
            "highest sales",
            "top sellers by",
            "how many orders",
            "average payment",
            "payment_type",
            "order_status",
        ]
    ):
        return "sql_analytics", ["sql_tool"]

    if re.search(r"\b(seller_\d{3}|[a-f0-9]{32})\b", q) or any(
        w in q for w in ["merchant", "seller", "suspicious", "risk increased", "investigate"]
    ):
        tools = ["document_search", "merchant_analytics", "graph_search"]
        if any(w in q for w in ["sql", "revenue", "orders", "count", "top"]):
            tools.append("sql_tool")
        return "merchant_investigation", tools

    if any(
        w in q
        for w in [
            "how many",
            "top ",
            "highest",
            "lowest",
            "average",
            "total ",
            "count ",
            "which sellers",
            "payment_type",
            "order_status",
            "sql",
        ]
    ):
        return "sql_analytics", ["sql_tool"]

    if any(
        w in q
        for w in [
            "ieee",
            "productcd",
            "card6",
            "devicetype",
            "transactionamt",
            "fraud rate",
        ]
    ):
        return "transaction_analytics", ["transaction_analytics", "document_search"]

    if any(
        w in q
        for w in [
            "chargeback",
            "friendly fraud",
            "cnp",
            "card-not-present",
            "ato",
            "account takeover",
            "aml",
            "kyc",
            "structuring",
            "rolling reserve",
            "installment",
            "dispute",
            "olist",
            "policy",
            "what is",
            "explain",
            "define",
        ]
    ):
        return "rag_only", ["document_search"]

    # Out-of-domain or ambiguous -> run document_search which will abstain if score is low
    return "rag_only", ["document_search"]
