from pathlib import Path

from financial_intelligence.graph.graph_builder import build_olist_knowledge_graph, load_knowledge_graph
from financial_intelligence.graph.graph_retriever import GraphRetriever
from financial_intelligence.ingestion.data_loader import generate_synthetic_olist_tables
from financial_intelligence.ingestion.preprocessing import clean_olist_tables, save_olist_to_sqlite


def test_knowledge_graph_build_and_query(tmp_path: Path) -> None:
    tables = clean_olist_tables(generate_synthetic_olist_tables())
    db_path = save_olist_to_sqlite(tables, tmp_path / "olist.db")
    g_path = tmp_path / "kg.graphml"

    G = build_olist_knowledge_graph(db_path, g_path)
    assert G.number_of_nodes() > 0
    loaded = load_knowledge_graph(g_path)
    retriever = GraphRetriever(loaded)

    res = retriever.investigate_seller("seller_007")
    assert res["found"] is True
    assert res["total_orders"] > 0
