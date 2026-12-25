"""Pydantic request and response schemas for the FastAPI service."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    llm_provider: str
    vector_store_loaded: bool
    database_exists: bool
    fraud_model_loaded: bool
    knowledge_graph_loaded: bool


class InvestigateRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    transaction_payload: dict[str, Any] | None = None


class InvestigateResponse(BaseModel):
    question: str
    intent: str
    selected_tools: list[str]
    safety_flagged: bool
    abstained: bool
    answer: str
    citations: list[str]
    limitations: list[str]
    tool_outputs: dict[str, Any] = Field(default_factory=dict)


class FraudPredictRequest(BaseModel):
    transaction: dict[str, Any]


class FraudPredictResponse(BaseModel):
    fraud_probability: float
    risk_tier: str
    top_risk_signals: list[dict[str, Any]]
    disclaimer: str
