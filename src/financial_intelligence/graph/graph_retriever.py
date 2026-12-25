"""GraphRAG neighborhood and risk-pattern retriever on the Olist Knowledge Graph."""

from __future__ import annotations

from collections import Counter
from typing import Any

import networkx as nx


class GraphRetriever:
    def __init__(self, graph: nx.DiGraph) -> None:
        self.graph = graph

    def investigate_seller(self, seller_id: str) -> dict[str, Any]:
        """Retrieve connected orders, customers, products, payments, and co-connected sellers."""
        s_node = f"seller:{seller_id}" if not seller_id.startswith("seller:") else seller_id
        if s_node not in self.graph:
            return {
                "found": False,
                "seller_id": seller_id,
                "message": f"Seller '{seller_id}' not found in knowledge graph.",
            }

        connected_orders = [
            u for u, _, d in self.graph.in_edges(s_node, data=True) if d.get("relation") == "FULFILLED_BY"
        ]
        status_counts: Counter[str] = Counter()
        low_review_orders = 0
        customers: set[str] = set()
        products: set[str] = set()
        high_installment_orders = 0

        for oid in connected_orders:
            odata = self.graph.nodes[oid]
            status = str(odata.get("status", "unknown"))
            status_counts[status] += 1
            if int(odata.get("review_score", 5)) <= 2:
                low_review_orders += 1

            for u, _, d in self.graph.in_edges(oid, data=True):
                if d.get("relation") == "PLACED_ORDER":
                    customers.add(u)

            for _, v, d in self.graph.out_edges(oid, data=True):
                if d.get("relation") == "CONTAINS_PRODUCT":
                    products.add(v)
                elif d.get("relation") == "PAID_WITH":
                    if int(self.graph.nodes[v].get("installments", 1)) >= 6:
                        high_installment_orders += 1

        # Find other sellers sharing customers with this seller
        shared_sellers: Counter[str] = Counter()
        for cid in customers:
            for _, oid, d in self.graph.out_edges(cid, data=True):
                if d.get("relation") == "PLACED_ORDER":
                    for _, other_s, sd in self.graph.out_edges(oid, data=True):
                        if sd.get("relation") == "FULFILLED_BY" and other_s != s_node:
                            shared_sellers[other_s] += 1

        return {
            "found": True,
            "seller_id": seller_id,
            "total_orders": len(connected_orders),
            "unique_customers": len(customers),
            "unique_products": len(products),
            "order_status_breakdown": dict(status_counts),
            "low_review_orders": low_review_orders,
            "high_installment_orders": high_installment_orders,
            "shared_customer_sellers": [
                {"seller": s.replace("seller:", ""), "shared_orders": cnt}
                for s, cnt in shared_sellers.most_common(5)
            ],
        }
