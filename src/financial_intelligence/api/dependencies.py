"""Dependency container for the FastAPI service."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from financial_intelligence.agents.graph import build_investigation_graph
from financial_intelligence.agents.nodes import AgentDependencies
from financial_intelligence.graph.graph_builder import load_knowledge_graph
from financial_intelligence.graph.graph_retriever import GraphRetriever
from financial_intelligence.llm.client import LLMClient
from financial_intelligence.ml.predictor import FraudPredictor
from financial_intelligence.rag.rag_pipeline import RAGPipeline
from financial_intelligence.rag.reranker import Reranker
from financial_intelligence.rag.vector_store import FAISSVectorStore
from financial_intelligence.utils.config import AppConfig, load_config


@dataclass
class ServiceContainer:
    config: AppConfig
    llm: LLMClient
    vector_store: FAISSVectorStore | None
    rag: RAGPipeline | None
    predictor: FraudPredictor | None
    graph_retriever: GraphRetriever | None
    agent_app: object | None


@lru_cache(maxsize=1)
def get_container() -> ServiceContainer:
    cfg = load_config()
    llm = LLMClient(cfg.llm)

    vector_store = (
        FAISSVectorStore.load(cfg.paths.vector_store_dir)
        if (
            (cfg.paths.vector_store_dir / "index.faiss").exists()
            or (cfg.paths.vector_store_dir / "vectors.npy").exists()
        )
        else None
    )
    rag = (
        RAGPipeline(
            vector_store,
            llm,
            config=cfg.retrieval,
            reranker=Reranker(cfg.reranker_model, use_cross_encoder=False),
        )
        if vector_store is not None
        else None
    )
    predictor = (
        FraudPredictor(
            cfg.paths.model_artifact_path,
            high_threshold=cfg.high_risk_threshold,
            medium_threshold=cfg.medium_risk_threshold,
        )
        if cfg.paths.model_artifact_path.exists()
        else None
    )
    graph_retriever = (
        GraphRetriever(load_knowledge_graph(cfg.paths.graph_path))
        if (
            cfg.paths.graph_path.exists()
            or cfg.paths.graph_path.with_suffix(".pkl").exists()
        )
        else None
    )

    agent_app = None
    if rag is not None:
        deps = AgentDependencies(
            rag=rag,
            llm=llm,
            db_path=cfg.paths.sqlite_db_path,
            ieee_parquet_path=cfg.paths.processed_data_dir / "ieee_cis_processed.parquet",
            predictor=predictor,
            graph_retriever=graph_retriever,
        )
        agent_app = build_investigation_graph(deps)

    return ServiceContainer(
        config=cfg,
        llm=llm,
        vector_store=vector_store,
        rag=rag,
        predictor=predictor,
        graph_retriever=graph_retriever,
        agent_app=agent_app,
    )
