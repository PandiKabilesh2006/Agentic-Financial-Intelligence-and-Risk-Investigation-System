"""State definition for the LangGraph financial investigation agent."""

from __future__ import annotations

from typing import Any, TypedDict


class InvestigationState(TypedDict, total=False):
    question: str
    transaction_payload: dict[str, Any] | None
    safety_flagged: bool
    safety_reason: str
    intent: str
    selected_tools: list[str]
    tool_outputs: dict[str, Any]
    citations: list[str]
    answer: str
    abstained: bool
    limitations: list[str]
    errors: list[str]
