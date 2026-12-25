from pathlib import Path

from financial_intelligence.ingestion.document_loader import load_documents_from_dir
from financial_intelligence.llm.client import LLMClient
from financial_intelligence.rag.chunking import chunk_corpus
from financial_intelligence.rag.embeddings import EmbeddingModel
from financial_intelligence.rag.rag_pipeline import RAGPipeline
from financial_intelligence.rag.reranker import Reranker
from financial_intelligence.rag.vector_store import FAISSVectorStore
from financial_intelligence.utils.config import LLMConfig


def test_hybrid_rag_pipeline_and_abstention(tmp_path: Path) -> None:
    docs = load_documents_from_dir(Path("data/raw/documents"))
    chunks = chunk_corpus(docs, chunk_size=200, chunk_overlap=40)
    embedder = EmbeddingModel(use_dense=False)
    store = FAISSVectorStore(embedder=embedder)
    store.build(chunks)
    store.save(tmp_path / "vs")

    loaded = FAISSVectorStore.load(tmp_path / "vs", use_dense=False)
    rag = RAGPipeline(
        loaded,
        LLMClient(LLMConfig(provider="local_fallback")),
        reranker=Reranker(use_cross_encoder=False),
    )

    resp = rag.answer("What is friendly fraud and chargeback representment?")
    assert not resp.abstained
    assert "doc_chargebacks" in resp.citations

    ood = rag.answer("What is the boiling point of liquid nitrogen on Mars?", min_score_threshold=0.95)
    assert ood.abstained
