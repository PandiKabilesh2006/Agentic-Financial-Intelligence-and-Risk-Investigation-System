"""FAISS vector store with automatic NumPy exact inner-product fallback if FAISS DLL is unavailable."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from financial_intelligence.rag.chunking import DocumentChunk
from financial_intelligence.rag.embeddings import EmbeddingModel
from financial_intelligence.utils.helpers import ensure_dir
from financial_intelligence.utils.logger import get_logger

logger = get_logger(__name__)

try:
    import faiss  # type: ignore

    _HAS_FAISS = True
except Exception as exc:
    faiss = None  # type: ignore
    _HAS_FAISS = False
    logger.warning("FAISS unavailable (%s); using NumPy exact inner-product index fallback.", exc)


class FAISSVectorStore:
    """In-memory and disk-persisted vector store (FAISS IndexFlatIP or NumPy fallback)."""

    def __init__(self, embedder: EmbeddingModel) -> None:
        self.embedder = embedder
        self.index = None
        self.vectors: np.ndarray | None = None
        self.chunks: list[DocumentChunk] = []

    def build(self, chunks: list[DocumentChunk]) -> None:
        if not chunks:
            raise ValueError("Cannot build vector index from empty chunk list.")
        texts = [c.text for c in chunks]
        vectors = self.embedder.fit_transform(texts)
        self.vectors = np.asarray(vectors, dtype=np.float32)
        dim = self.vectors.shape[1]

        if _HAS_FAISS and faiss is not None:
            self.index = faiss.IndexFlatIP(dim)
            self.index.add(self.vectors)
            backend_name = "faiss"
        else:
            self.index = None
            backend_name = "numpy_ip"

        self.chunks = chunks
        logger.info(
            "Built vector index (%s) with %d chunks (dim=%d, emb=%s)",
            backend_name,
            len(chunks),
            dim,
            self.embedder.backend,
        )

    def search(
        self, query: str, top_k: int = 5, category: str | None = None
    ) -> list[tuple[DocumentChunk, float]]:
        if not self.chunks or (self.index is None and self.vectors is None):
            return []
        q_vec = self.embedder.encode_queries([query])
        fetch_k = min(len(self.chunks), top_k * 3 if category else top_k)

        if self.index is not None:
            scores, indices = self.index.search(q_vec, fetch_k)
            score_list = scores[0]
            idx_list = indices[0]
        else:
            assert self.vectors is not None
            sims = (self.vectors @ q_vec.T).reshape(-1)
            idx_list = np.argsort(-sims)[:fetch_k]
            score_list = sims[idx_list]

        results: list[tuple[DocumentChunk, float]] = []
        for score, idx in zip(score_list, idx_list):
            i = int(idx)
            if i < 0 or i >= len(self.chunks):
                continue
            chunk = self.chunks[i]
            if category and chunk.category != category:
                continue
            results.append((chunk, float(score)))
            if len(results) >= top_k:
                break
        return results

    def save(self, directory: Path) -> None:
        if self.vectors is None and self.index is None:
            raise RuntimeError("Index has not been built.")
        ensure_dir(directory)
        if self.index is not None and _HAS_FAISS and faiss is not None:
            faiss.write_index(self.index, str(directory / "index.faiss"))
        if self.vectors is not None:
            np.save(directory / "vectors.npy", self.vectors)
        with (directory / "chunks.json").open("w", encoding="utf-8") as f:
            json.dump([c.model_dump() for c in self.chunks], f, indent=2)
        with (directory / "embedder.pkl").open("wb") as f:
            pickle.dump(
                {
                    "model_name": self.embedder.model_name,
                    "backend": self.embedder.backend,
                    "tfidf": self.embedder._tfidf,
                },
                f,
            )

    @classmethod
    def load(cls, directory: Path, use_dense: bool = True) -> "FAISSVectorStore":
        with (directory / "embedder.pkl").open("rb") as f:
            meta = pickle.load(f)
        embedder = EmbeddingModel(
            model_name=meta["model_name"],
            use_dense=use_dense and meta["backend"] == "sentence_transformers",
        )
        if meta.get("tfidf") is not None:
            embedder._tfidf = meta["tfidf"]
        store = cls(embedder=embedder)

        vec_path = directory / "vectors.npy"
        if vec_path.exists():
            store.vectors = np.load(vec_path)
        faiss_path = directory / "index.faiss"
        if faiss_path.exists() and _HAS_FAISS and faiss is not None:
            store.index = faiss.read_index(str(faiss_path))

        with (directory / "chunks.json").open("r", encoding="utf-8") as f:
            store.chunks = [DocumentChunk(**item) for item in json.load(f)]
        return store
