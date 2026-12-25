"""Dense semantic retriever backed by FAISS."""

from __future__ import annotations

from financial_intelligence.rag.chunking import DocumentChunk
from financial_intelligence.rag.vector_store import FAISSVectorStore


class DenseRetriever:
    def __init__(self, vector_store: FAISSVectorStore) -> None:
        self.vector_store = vector_store

    def retrieve(
        self, query: str, top_k: int = 10, category: str | None = None
    ) -> list[tuple[DocumentChunk, float]]:
        return self.vector_store.search(query=query, top_k=top_k, category=category)
