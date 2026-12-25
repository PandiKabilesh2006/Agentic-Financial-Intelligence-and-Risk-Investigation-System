"""Hybrid retriever combining dense and BM25 rankings via Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from financial_intelligence.rag.bm25_retriever import BM25Retriever
from financial_intelligence.rag.chunking import DocumentChunk
from financial_intelligence.rag.dense_retriever import DenseRetriever


class HybridRetriever:
    def __init__(
        self,
        dense: DenseRetriever,
        bm25: BM25Retriever,
        dense_weight: float = 0.6,
        bm25_weight: float = 0.4,
        rrf_k: int = 60,
    ) -> None:
        self.dense = dense
        self.bm25 = bm25
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        dense_top_k: int = 10,
        bm25_top_k: int = 10,
        category: str | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        dense_hits = self.dense.retrieve(query, top_k=dense_top_k, category=category)
        bm25_hits = self.bm25.retrieve(query, top_k=bm25_top_k, category=category)

        fused_scores: dict[str, float] = {}
        chunk_map: dict[str, DocumentChunk] = {}

        for rank, (chunk, _) in enumerate(dense_hits, start=1):
            chunk_map[chunk.chunk_id] = chunk
            fused_scores[chunk.chunk_id] = fused_scores.get(chunk.chunk_id, 0.0) + (
                self.dense_weight / (self.rrf_k + rank)
            )

        for rank, (chunk, _) in enumerate(bm25_hits, start=1):
            chunk_map[chunk.chunk_id] = chunk
            fused_scores[chunk.chunk_id] = fused_scores.get(chunk.chunk_id, 0.0) + (
                self.bm25_weight / (self.rrf_k + rank)
            )

        ranked = sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [(chunk_map[cid], score) for cid, score in ranked]
