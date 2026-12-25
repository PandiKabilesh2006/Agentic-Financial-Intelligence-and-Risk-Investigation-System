"""Retrieval evaluation metrics: Recall@K, Precision@K, MRR, and nDCG@K."""

from __future__ import annotations

import math
from typing import Any

from financial_intelligence.rag.rag_pipeline import RAGPipeline


def dcg_at_k(relevances: list[int], k: int) -> float:
    return sum(
        (rel / math.log2(idx + 2))
        for idx, rel in enumerate(relevances[:k])
        if rel > 0
    )


def ndcg_at_k(retrieved_docs: list[str], relevant_docs: set[str], k: int) -> float:
    relevances = [1 if d in relevant_docs else 0 for d in retrieved_docs[:k]]
    actual_dcg = dcg_at_k(relevances, k)
    ideal_rels = sorted([1] * min(len(relevant_docs), k) + [0] * max(0, k - len(relevant_docs)), reverse=True)
    ideal_dcg = dcg_at_k(ideal_rels, k)
    return actual_dcg / ideal_dcg if ideal_dcg > 0 else 0.0


def evaluate_retrieval(
    rag: RAGPipeline,
    questions: list[dict[str, Any]],
    mode: str = "hybrid",
    k_values: list[int] | None = None,
) -> dict[str, Any]:
    ks = k_values or [1, 3, 5]
    max_k = max(ks)
    totals: dict[str, float] = {f"recall@{k}": 0.0 for k in ks}
    totals.update({f"precision@{k}": 0.0 for k in ks})
    totals.update({f"ndcg@{k}": 0.0 for k in ks})
    mrr_sum = 0.0

    for item in questions:
        q = item["question"]
        relevant = set(item["expected_doc_ids"])
        _, hits = rag.retrieve(q, mode=mode, top_k=max_k)
        # Deduplicate doc_ids in rank order
        seen: list[str] = []
        for chunk, _ in hits:
            if chunk.doc_id not in seen:
                seen.append(chunk.doc_id)

        rr = 0.0
        for rank, doc_id in enumerate(seen, start=1):
            if doc_id in relevant:
                rr = 1.0 / rank
                break
        mrr_sum += rr

        for k in ks:
            top_k_docs = seen[:k]
            hits_k = len(set(top_k_docs) & relevant)
            totals[f"recall@{k}"] += hits_k / max(len(relevant), 1)
            totals[f"precision@{k}"] += hits_k / max(k, 1)
            totals[f"ndcg@{k}"] += ndcg_at_k(seen, relevant, k)

    n = max(len(questions), 1)
    metrics = {metric: round(val / n, 4) for metric, val in totals.items()}
    metrics["mrr"] = round(mrr_sum / n, 4)
    metrics["num_questions"] = len(questions)
    metrics["mode"] = mode
    return metrics
