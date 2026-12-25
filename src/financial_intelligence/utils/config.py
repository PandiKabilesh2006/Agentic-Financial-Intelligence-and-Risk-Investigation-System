"""Configuration loader combining YAML configs and environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[3]
load_dotenv(ROOT_DIR / ".env")


class PathsConfig(BaseModel):
    raw_ieee_dir: Path = ROOT_DIR / "data/raw/ieee_cis"
    raw_olist_dir: Path = ROOT_DIR / "data/raw/olist"
    raw_docs_dir: Path = ROOT_DIR / "data/raw/documents"
    processed_docs_dir: Path = ROOT_DIR / "data/processed/documents"
    processed_data_dir: Path = ROOT_DIR / "data/processed/datasets"
    sqlite_db_path: Path = ROOT_DIR / "data/processed/datasets/olist.db"
    vector_store_dir: Path = ROOT_DIR / "artifacts/vector_store"
    model_artifact_path: Path = ROOT_DIR / "artifacts/models/ieee_fraud_lgbm.joblib"
    graph_path: Path = ROOT_DIR / "artifacts/graph/olist_kg.graphml"
    eval_data_dir: Path = ROOT_DIR / "data/evaluation"
    eval_results_dir: Path = ROOT_DIR / "artifacts/evaluation_results"


class DatabaseConfig(BaseModel):
    read_only: bool = True
    timeout_seconds: float = 5.0
    max_rows: int = 100


class LLMConfig(BaseModel):
    provider: str = Field(default_factory=lambda: os.getenv("LLM_PROVIDER", "local_fallback"))
    openai_model: str = Field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    anthropic_model: str = Field(default_factory=lambda: os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest"))
    temperature: float = 0.0
    max_tokens: int = 1200


class RetrievalConfig(BaseModel):
    chunk_size: int = 450
    chunk_overlap: int = 75
    dense_top_k: int = 10
    bm25_top_k: int = 10
    hybrid_top_k: int = 10
    final_top_k: int = 5
    rrf_k: int = 60
    dense_weight: float = 0.6
    bm25_weight: float = 0.4
    use_reranker: bool = True
    use_query_rewriter: bool = True


class AppConfig(BaseModel):
    paths: PathsConfig = Field(default_factory=PathsConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    embedding_model: str = Field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))
    reranker_model: str = Field(default_factory=lambda: os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))
    high_risk_threshold: float = 0.70
    medium_risk_threshold: float = 0.35


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(config_dir: Path | None = None) -> AppConfig:
    cfg_dir = config_dir or (ROOT_DIR / "configs")
    base_cfg = _load_yaml(cfg_dir / "config.yaml")
    model_cfg = _load_yaml(cfg_dir / "model_config.yaml")
    ret_cfg = _load_yaml(cfg_dir / "retrieval_config.yaml")

    raw_paths = base_cfg.get("paths", {})
    resolved_paths = {
        k: (ROOT_DIR / v if not Path(v).is_absolute() else Path(v))
        for k, v in raw_paths.items()
    }
    paths = PathsConfig(**resolved_paths)
    database = DatabaseConfig(**base_cfg.get("database", {}))

    llm_dict = dict(model_cfg.get("llm", {}))
    if os.getenv("LLM_PROVIDER"):
        llm_dict["provider"] = os.getenv("LLM_PROVIDER")
    llm = LLMConfig(**llm_dict)

    chunk_dict = ret_cfg.get("chunking", {})
    ret_dict = ret_cfg.get("retrieval", {})
    retrieval = RetrievalConfig(
        chunk_size=chunk_dict.get("chunk_size", 450),
        chunk_overlap=chunk_dict.get("chunk_overlap", 75),
        **{k: v for k, v in ret_dict.items() if k in RetrievalConfig.model_fields},
    )

    emb_cfg = model_cfg.get("embeddings", {})
    rerank_cfg = model_cfg.get("reranker", {})
    fraud_cfg = model_cfg.get("fraud_ml", {})

    return AppConfig(
        paths=paths,
        database=database,
        llm=llm,
        retrieval=retrieval,
        embedding_model=os.getenv("EMBEDDING_MODEL", emb_cfg.get("model_name", "BAAI/bge-small-en-v1.5")),
        reranker_model=os.getenv("RERANKER_MODEL", rerank_cfg.get("model_name", "cross-encoder/ms-marco-MiniLM-L-6-v2")),
        high_risk_threshold=fraud_cfg.get("high_risk_threshold", 0.70),
        medium_risk_threshold=fraud_cfg.get("medium_risk_threshold", 0.35),
    )
