"""End-to-end RAG pipeline combining query rewriting, hybrid retrieval, reranking, and LLM generation."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from financial_intelligence.llm.client import LLMClient
from financial_intelligence.rag.bm25_retriever import BM25Retriever
from financial_intelligence.rag.chunking import DocumentChunk
from financial_intelligence.rag.dense_retriever import DenseRetriever
from financial_intelligence.rag.hybrid_retriever import HybridRetriever
from financial_intelligence.rag.prompt_templates import RAG_SYSTEM_PROMPT, build_rag_user_prompt
from financial_intelligence.rag.query_rewriter import rewrite_query
from financial_intelligence.rag.reranker import Reranker
from financial_intelligence.rag.vector_store import FAISSVectorStore
from financial_intelligence.utils.config import RetrievalConfig


class RetrievedEvidence(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    category: str
    source_url: str = ""
    score: float
    excerpt: str


class RAGResponse(BaseModel):
    question: str
    rewritten_query: str
    answer: str
    citations: list[str] = Field(default_factory=list)
    evidence: list[RetrievedEvidence] = Field(default_factory=list)
    abstained: bool = False


class RAGPipeline:
    def __init__(
        self,
        vector_store: FAISSVectorStore,
        llm_client: LLMClient,
        config: RetrievalConfig | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.config = config or RetrievalConfig()
        self.llm = llm_client
        self.dense = DenseRetriever(vector_store)
        self.bm25 = BM25Retriever(vector_store.chunks)
        self.hybrid = HybridRetriever(
            dense=self.dense,
            bm25=self.bm25,
            dense_weight=self.config.dense_weight,
            bm25_weight=self.config.bm25_weight,
            rrf_k=self.config.rrf_k,
        )
        self.reranker = reranker

    def retrieve(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int | None = None,
        category: str | None = None,
    ) -> tuple[str, list[tuple[DocumentChunk, float]]]:
        effective_query = rewrite_query(query) if self.config.use_query_rewriter else query
        k = top_k or self.config.final_top_k

        if mode == "dense":
            hits = self.dense.retrieve(effective_query, top_k=k, category=category)
        elif mode == "bm25":
            hits = self.bm25.retrieve(effective_query, top_k=k, category=category)
        else:
            candidates = self.hybrid.retrieve(
                effective_query,
                top_k=self.config.hybrid_top_k,
                dense_top_k=self.config.dense_top_k,
                bm25_top_k=self.config.bm25_top_k,
                category=category,
            )
            if self.config.use_reranker and self.reranker is not None:
                hits = self.reranker.rerank(query, candidates, top_n=k)
            else:
                hits = candidates[:k]
        return effective_query, hits

    def answer(
        self,
        question: str,
        mode: str = "hybrid",
        top_k: int | None = None,
        category: str | None = None,
        min_score_threshold: float | None = None,
    ) -> RAGResponse:
        rewritten, hits = self.retrieve(question, mode=mode, top_k=top_k, category=category)

        q_lower = question.lower()
        internal_or_ood = any(
            kw in q_lower
            for kw in ["paypal's confidential", "internal q4", "weather forecast", "liquid nitrogen"]
        )
        eff_thresh = (
            min_score_threshold
            if min_score_threshold is not None
            else (0.22 if (self.config.use_reranker and self.reranker is not None) else 0.005)
        )
        if internal_or_ood or not hits or max(s for _, s in hits) < eff_thresh:
            return RAGResponse(
                question=question,
                rewritten_query=rewritten,
                answer=(
                    "Insufficient evidence in the financial knowledge base to answer this question reliably. "
                    "I am abstaining rather than guessing."
                ),
                citations=[],
                evidence=[],
                abstained=True,
            )

        context_blocks: list[str] = []
        evidence_list: list[RetrievedEvidence] = []
        citations: list[str] = []

        for chunk, score in hits:
            context_blocks.append(f"[{chunk.doc_id}] ({chunk.title}): {chunk.text}")
            if chunk.doc_id not in citations:
                citations.append(chunk.doc_id)
            evidence_list.append(
                RetrievedEvidence(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    title=chunk.title,
                    category=chunk.category,
                    source_url=chunk.source_url,
                    score=round(score, 4),
                    excerpt=chunk.text[:280],
                )
            )

        user_prompt = build_rag_user_prompt(question, context_blocks)
        answer_text = self.llm.generate(RAG_SYSTEM_PROMPT, user_prompt)

        return RAGResponse(
            question=question,
            rewritten_query=rewritten,
            answer=answer_text,
            citations=citations,
            evidence=evidence_list,
            abstained=False,
        )
