"""Build and persist a NetworkX Knowledge Graph from the Olist SQLite database."""

from __future__ import annotations

from pathlib import Path

import networkx as nx

from financial_intelligence.database.connection import get_readonly_connection
from financial_intelligence.utils.helpers import ensure_dir
from financial_intelligence.utils.logger import get_logger

logger = get_logger(__name__)


def build_olist_knowledge_graph(db_path: Path, graph_path: Path | None = None) -> nx.DiGraph:
    """Construct a directed entity-relationship graph from Olist tables."""
    G = nx.DiGraph()

    with get_readonly_connection(db_path) as conn:
        orders = conn.execute(
            "SELECT order_id, customer_id, order_status, order_purchase_timestamp FROM orders"
        ).fetchall()
        for r in orders:
            oid = f"order:{r['order_id']}"
            cid = f"customer:{r['customer_id']}"
            G.add_node(oid, node_type="order", status=r["order_status"], ts=r["order_purchase_timestamp"])
            G.add_node(cid, node_type="customer")
            G.add_edge(cid, oid, relation="PLACED_ORDER")

        items = conn.execute(
            "SELECT order_id, product_id, seller_id, price, freight_value FROM order_items"
        ).fetchall()
        for r in items:
            oid = f"order:{r['order_id']}"
            sid = f"seller:{r['seller_id']}"
            pid = f"product:{r['product_id']}"
            G.add_node(sid, node_type="seller")
            G.add_node(pid, node_type="product")
            G.add_edge(oid, sid, relation="FULFILLED_BY", price=float(r["price"]))
            G.add_edge(oid, pid, relation="CONTAINS_PRODUCT")
            G.add_edge(sid, pid, relation="SELLS")

        payments = conn.execute(
            "SELECT order_id, payment_type, payment_installments, payment_value FROM order_payments"
        ).fetchall()
        for r in payments:
            oid = f"order:{r['order_id']}"
            pay_id = f"payment:{r['order_id']}"
            G.add_node(
                pay_id,
                node_type="payment",
                payment_type=r["payment_type"],
                installments=int(r["payment_installments"]),
                value=float(r["payment_value"]),
            )
            G.add_edge(oid, pay_id, relation="PAID_WITH")

        reviews = conn.execute(
            "SELECT order_id, review_score FROM order_reviews"
        ).fetchall()
        for r in reviews:
            oid = f"order:{r['order_id']}"
            if oid in G:
                G.nodes[oid]["review_score"] = int(r["review_score"])

    if graph_path is not None:
        ensure_dir(graph_path.parent)
        import pickle

        pkl_path = graph_path.with_suffix(".pkl")
        with pkl_path.open("wb") as f:
            pickle.dump(G, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info(
            "Saved Olist Knowledge Graph (%d nodes, %d edges) to %s",
            G.number_of_nodes(),
            G.number_of_edges(),
            pkl_path,
        )
    return G


def load_knowledge_graph(graph_path: Path) -> nx.DiGraph:
    import pickle

    pkl_path = graph_path.with_suffix(".pkl")
    if pkl_path.exists():
        with pkl_path.open("rb") as f:
            return pickle.load(f)
    return nx.read_graphml(graph_path)
