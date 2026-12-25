"""Knowledge graph search tool."""

from __future__ import annotations

from typing import Any

from financial_intelligence.graph.graph_retriever import GraphRetriever


def run_graph_search(retriever: GraphRetriever, seller_id: str) -> dict[str, Any]:
    res = retriever.investigate_seller(seller_id)
    return {"tool": "graph_search", **res}
