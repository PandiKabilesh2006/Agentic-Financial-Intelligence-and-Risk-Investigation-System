"""Build and persist the Olist Knowledge Graph."""

from __future__ import annotations

from financial_intelligence.graph.graph_builder import build_olist_knowledge_graph
from financial_intelligence.utils.config import load_config


def main() -> None:
    cfg = load_config()
    build_olist_knowledge_graph(cfg.paths.sqlite_db_path, cfg.paths.graph_path)


if __name__ == "__main__":
    main()
