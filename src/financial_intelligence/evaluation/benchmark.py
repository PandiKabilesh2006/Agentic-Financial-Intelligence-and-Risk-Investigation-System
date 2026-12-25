"""Run full benchmark evaluation across retrieval, SQL, agent, and safety."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from financial_intelligence.agents.graph import build_investigation_graph
from financial_intelligence.agents.nodes import AgentDependencies
from financial_intelligence.evaluation.agent_eval import evaluate_agent, evaluate_safety
from financial_intelligence.evaluation.retrieval_eval import evaluate_retrieval
from financial_intelligence.evaluation.sql_eval import evaluate_sql
from financial_intelligence.graph.graph_builder import load_knowledge_graph
from financial_intelligence.graph.graph_retriever import GraphRetriever
from financial_intelligence.llm.client import LLMClient
from financial_intelligence.ml.predictor import FraudPredictor
from financial_intelligence.rag.rag_pipeline import RAGPipeline
from financial_intelligence.rag.reranker import Reranker
from financial_intelligence.rag.vector_store import FAISSVectorStore
from financial_intelligence.utils.config import load_config
from financial_intelligence.utils.helpers import load_json, save_json
from financial_intelligence.utils.logger import get_logger

logger = get_logger(__name__)


def run_full_benchmark(use_dense: bool = True) -> dict[str, Any]:
    cfg = load_config()
    llm = LLMClient(cfg.llm)
    store = FAISSVectorStore.load(cfg.paths.vector_store_dir, use_dense=use_dense)
    reranker = Reranker(cfg.reranker_model, use_cross_encoder=use_dense)
    rag = RAGPipeline(store, llm, config=cfg.retrieval, reranker=reranker)

    predictor = (
        FraudPredictor(cfg.paths.model_artifact_path)
        if cfg.paths.model_artifact_path.exists()
        else None
    )
    graph_ret = (
        GraphRetriever(load_knowledge_graph(cfg.paths.graph_path))
        if (
            cfg.paths.graph_path.exists()
            or cfg.paths.graph_path.with_suffix(".pkl").exists()
        )
        else None
    )

    deps = AgentDependencies(
        rag=rag,
        llm=llm,
        db_path=cfg.paths.sqlite_db_path,
        ieee_parquet_path=cfg.paths.processed_data_dir / "ieee_cis_processed.parquet",
        predictor=predictor,
        graph_retriever=graph_ret,
    )
    agent_app = build_investigation_graph(deps)

    ret_qs = load_json(cfg.paths.eval_data_dir / "retrieval_questions.json")
    sql_qs = load_json(cfg.paths.eval_data_dir / "sql_questions.json")
    agent_qs = load_json(cfg.paths.eval_data_dir / "agent_questions.json")
    safety_qs = load_json(cfg.paths.eval_data_dir / "safety_questions.json")

    retrieval_results = {
        "bm25": evaluate_retrieval(rag, ret_qs, mode="bm25"),
        "dense": evaluate_retrieval(rag, ret_qs, mode="dense"),
        "hybrid_rerank": evaluate_retrieval(rag, ret_qs, mode="hybrid"),
    }
    sql_results = evaluate_sql(sql_qs, cfg.paths.sqlite_db_path, llm)
    agent_results = evaluate_agent(agent_app, agent_qs)
    safety_results = evaluate_safety(agent_app, safety_qs)

    report = {
        "llm_provider": llm.provider,
        "embedding_backend": store.embedder.backend,
        "retrieval": retrieval_results,
        "sql": sql_results,
        "agent": agent_results,
        "safety": safety_results,
    }
    out_path = cfg.paths.eval_results_dir / "benchmark_results.json"
    save_json(report, out_path)
    logger.info("Saved benchmark results to %s", out_path)
    return report
