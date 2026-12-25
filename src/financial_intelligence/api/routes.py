"""API routes for health, investigation, and fraud scoring."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from financial_intelligence.api.dependencies import ServiceContainer, get_container
from financial_intelligence.api.schemas import (
    FraudPredictRequest,
    FraudPredictResponse,
    HealthResponse,
    InvestigateRequest,
    InvestigateResponse,
)

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(container: ServiceContainer = Depends(get_container)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        llm_provider=container.llm.provider,
        vector_store_loaded=container.vector_store is not None,
        database_exists=container.config.paths.sqlite_db_path.exists(),
        fraud_model_loaded=container.predictor is not None,
        knowledge_graph_loaded=container.graph_retriever is not None,
    )


@router.post("/investigate", response_model=InvestigateResponse)
def investigate(
    req: InvestigateRequest, container: ServiceContainer = Depends(get_container)
) -> InvestigateResponse:
    if container.agent_app is None:
        raise HTTPException(
            status_code=503,
            detail="Investigation agent is not initialized. Build vector store and data first.",
        )

    out = container.agent_app.invoke(
        {"question": req.question, "transaction_payload": req.transaction_payload}
    )
    return InvestigateResponse(
        question=req.question,
        intent=out.get("intent", "unknown"),
        selected_tools=out.get("selected_tools", []),
        safety_flagged=bool(out.get("safety_flagged", False)),
        abstained=bool(out.get("abstained", False)),
        answer=out.get("answer", ""),
        citations=out.get("citations", []),
        limitations=out.get("limitations", []),
        tool_outputs=out.get("tool_outputs", {}),
    )


@router.post("/predict-fraud", response_model=FraudPredictResponse)
def predict_fraud(
    req: FraudPredictRequest, container: ServiceContainer = Depends(get_container)
) -> FraudPredictResponse:
    if container.predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Fraud model artifact is not loaded. Run scripts/train_fraud_model.py first.",
        )
    res = container.predictor.predict(req.transaction)
    return FraudPredictResponse(**res.model_dump())
