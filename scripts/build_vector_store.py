"""Build and persist the FAISS vector store from processed financial documents."""

from __future__ import annotations

from financial_intelligence.ingestion.document_loader import load_documents_from_dir
from financial_intelligence.rag.chunking import chunk_corpus
from financial_intelligence.rag.embeddings import EmbeddingModel
from financial_intelligence.rag.vector_store import FAISSVectorStore
from financial_intelligence.utils.config import load_config
from financial_intelligence.utils.logger import get_logger

logger = get_logger(__name__)


def main(use_dense: bool = True) -> None:
    cfg = load_config()
    docs = load_documents_from_dir(cfg.paths.raw_docs_dir)
    chunks = chunk_corpus(
        docs,
        chunk_size=cfg.retrieval.chunk_size,
        chunk_overlap=cfg.retrieval.chunk_overlap,
    )
    embedder = EmbeddingModel(model_name=cfg.embedding_model, use_dense=use_dense)
    store = FAISSVectorStore(embedder=embedder)
    store.build(chunks)
    store.save(cfg.paths.vector_store_dir)
    logger.info(
        "Vector store saved to %s (%d chunks, backend=%s)",
        cfg.paths.vector_store_dir,
        len(chunks),
        embedder.backend,
    )


if __name__ == "__main__":
    main()
