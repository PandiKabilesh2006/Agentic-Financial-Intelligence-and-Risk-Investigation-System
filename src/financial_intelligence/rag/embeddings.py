"""CPU-friendly embedding generator with SentenceTransformers and TF-IDF fallback."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from financial_intelligence.utils.logger import get_logger

logger = get_logger(__name__)


class EmbeddingModel:
    """Generates normalized dense vectors using SentenceTransformers or TF-IDF fallback."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", use_dense: bool = True) -> None:
        self.model_name = model_name
        self._st_model = None
        self._tfidf: TfidfVectorizer | None = None
        self.backend = "tfidf"

        if use_dense:
            try:
                from sentence_transformers import SentenceTransformer

                self._st_model = SentenceTransformer(model_name, device="cpu")
                self.backend = "sentence_transformers"
                logger.info("Loaded SentenceTransformer model: %s", model_name)
            except Exception as exc:
                logger.warning(
                    "Could not load SentenceTransformer %s (%s). Falling back to TF-IDF vectors.",
                    model_name,
                    exc,
                )

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        if self._st_model is not None:
            vecs = self._st_model.encode(
                texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
            )
            return np.asarray(vecs, dtype=np.float32)

        self._tfidf = TfidfVectorizer(max_features=512, ngram_range=(1, 2), stop_words="english")
        mat = self._tfidf.fit_transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        if self._st_model is not None:
            vecs = self._st_model.encode(
                queries, batch_size=16, normalize_embeddings=True, show_progress_bar=False
            )
            return np.asarray(vecs, dtype=np.float32)

        if self._tfidf is None:
            raise RuntimeError("TF-IDF vectorizer must be fitted before encoding queries.")
        mat = self._tfidf.transform(queries).toarray().astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms
