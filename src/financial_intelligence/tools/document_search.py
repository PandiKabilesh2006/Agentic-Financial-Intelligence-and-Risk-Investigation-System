"""Document search tool wrapping the hybrid RAG pipeline."""

from __future__ import annotations

from typing import Any

from financial_intelligence.rag.rag_pipeline import RAGPipeline


def run_document_search(rag: RAGPipeline, query: str, top_k: int = 4) -> dict[str, Any]:
    resp = rag.answer(query, mode="hybrid", top_k=top_k)
    return {
        "tool": "document_search",
        "abstained": resp.abstained,
        "citations": resp.citations,
        "answer": resp.answer,
        "evidence": [e.model_dump() for e in resp.evidence],
    }
