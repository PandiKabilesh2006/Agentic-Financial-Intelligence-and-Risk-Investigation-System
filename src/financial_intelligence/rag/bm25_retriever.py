"""BM25 keyword retriever using rank-bm25."""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from financial_intelligence.rag.chunking import DocumentChunk


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


class BM25Retriever:
    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        self._tokenized = [_tokenize(f"{c.title} {c.text}") for c in chunks]
        self._bm25 = BM25Okapi(self._tokenized) if chunks else None

    def retrieve(
        self, query: str, top_k: int = 10, category: str | None = None
    ) -> list[tuple[DocumentChunk, float]]:
        if not self._bm25 or not self.chunks:
            return []
        q_tokens = _tokenize(query)
        scores = self._bm25.get_scores(q_tokens)
        ranked_indices = sorted(
            range(len(self.chunks)), key=lambda i: float(scores[i]), reverse=True
        )
        results: list[tuple[DocumentChunk, float]] = []
        for idx in ranked_indices:
            chunk = self.chunks[idx]
            if category and chunk.category != category:
                continue
            score = float(scores[idx])
            if score <= 0:
                continue
            results.append((chunk, score))
            if len(results) >= top_k:
                break
        return results
