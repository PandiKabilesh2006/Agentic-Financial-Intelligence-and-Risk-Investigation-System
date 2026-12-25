"""FastAPI application entrypoint."""

from __future__ import annotations

from fastapi import FastAPI

from financial_intelligence.api.routes import router

app = FastAPI(
    title="Agentic Financial Intelligence & Risk Investigation System",
    version="0.1.0",
    description="Evidence-grounded financial risk investigation API combining RAG, SQL analytics, ML fraud scoring, and Knowledge Graphs.",
)
app.include_router(router, prefix="/api/v1")
