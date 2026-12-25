"""Cross-encoder reranker with lexical overlap fallback for offline environments."""

from __future__ import annotations

import re

from financial_intelligence.rag.chunking import DocumentChunk
from financial_intelligence.utils.logger import get_logger

logger = get_logger(__name__)


class Reranker:
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        use_cross_encoder: bool = True,
    ) -> None:
        self.model_name = model_name
        self._ce = None
        if use_cross_encoder:
            try:
                from sentence_transformers import CrossEncoder

                self._ce = CrossEncoder(model_name, device="cpu")
                logger.info("Loaded CrossEncoder reranker: %s", model_name)
            except Exception as exc:
                logger.warning(
                    "Could not load CrossEncoder %s (%s). Using lexical overlap reranker.",
                    model_name,
                    exc,
                )

    def rerank(
        self, query: str, candidates: list[tuple[DocumentChunk, float]], top_n: int = 5
    ) -> list[tuple[DocumentChunk, float]]:
        if not candidates:
            return []

        if self._ce is not None:
            pairs = [(query, c.text) for c, _ in candidates]
            scores = self._ce.predict(pairs)
            scored = [(c, float(s)) for (c, _), s in zip(candidates, scores)]
            scored.sort(key=lambda x: x[1], reverse=True)
            return scored[:top_n]

        # Deterministic lexical overlap + base score fallback
        q_terms = set(re.findall(r"[a-z0-9_]+", query.lower()))
        rescored: list[tuple[DocumentChunk, float]] = []
        for chunk, base_score in candidates:
            c_terms = set(re.findall(r"[a-z0-9_]+", f"{chunk.title} {chunk.text}".lower()))
            overlap = len(q_terms & c_terms) / max(len(q_terms), 1)
            combined = 0.65 * overlap + 0.35 * min(base_score * 20.0, 1.0)
            rescored.append((chunk, float(combined)))
        rescored.sort(key=lambda x: x[1], reverse=True)
        return rescored[:top_n]
