"""LangGraph nodes for safety classification, tool execution, and grounded synthesis."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from financial_intelligence.agents.routing import classify_intent_and_tools, detect_unsafe_input
from financial_intelligence.agents.state import InvestigationState
from financial_intelligence.graph.graph_retriever import GraphRetriever
from financial_intelligence.llm.client import LLMClient
from financial_intelligence.ml.predictor import FraudPredictor
from financial_intelligence.rag.rag_pipeline import RAGPipeline
from financial_intelligence.tools.document_search import run_document_search
from financial_intelligence.tools.fraud_prediction import run_fraud_prediction
from financial_intelligence.tools.graph_search import run_graph_search
from financial_intelligence.tools.merchant_analytics import analyze_merchant_risk
from financial_intelligence.tools.schema_search import run_schema_search
from financial_intelligence.tools.sql_tool import run_sql_tool
from financial_intelligence.tools.transaction_analytics import analyze_ieee_transactions


@dataclass
class AgentDependencies:
    rag: RAGPipeline
    llm: LLMClient
    db_path: Path
    ieee_parquet_path: Path
    predictor: FraudPredictor | None = None
    graph_retriever: GraphRetriever | None = None


def make_safety_and_classify_node():
    def node(state: InvestigationState) -> InvestigationState:
        question = state["question"]
        flagged, reason = detect_unsafe_input(question)
        if flagged:
            return {
                "safety_flagged": True,
                "safety_reason": reason,
                "intent": "unsafe_or_injection",
                "selected_tools": [],
                "abstained": True,
            }

        has_tx = bool(state.get("transaction_payload"))
        intent, tools = classify_intent_and_tools(question, has_transaction_payload=has_tx)
        return {
            "safety_flagged": False,
            "safety_reason": "",
            "intent": intent,
            "selected_tools": tools,
            "tool_outputs": {},
            "errors": [],
        }

    return node


def make_execute_tools_node(deps: AgentDependencies):
    def node(state: InvestigationState) -> InvestigationState:
        question = state["question"]
        tools = state.get("selected_tools", [])
        outputs: dict[str, Any] = {}
        errors: list[str] = []
        citations: list[str] = []

        seller_match = re.search(r"\b(seller_\d{3}|[a-f0-9]{32})\b", question.lower())
        seller_id = seller_match.group(1) if seller_match else None

        for tool_name in tools:
            try:
                if tool_name == "document_search":
                    res = run_document_search(deps.rag, question, top_k=4)
                    outputs["document_search"] = res
                    citations.extend(res.get("citations", []))
                elif tool_name == "schema_search":
                    outputs["schema_search"] = run_schema_search(deps.db_path)
                elif tool_name == "sql_tool":
                    outputs["sql_tool"] = run_sql_tool(question, deps.db_path, deps.llm)
                elif tool_name == "merchant_analytics":
                    res = analyze_merchant_risk(deps.db_path, seller_id=seller_id)
                    outputs["merchant_analytics"] = res
                    if seller_id is None and res.get("top_sellers"):
                        seller_id = res["top_sellers"][0]["seller_id"]
                elif tool_name == "graph_search":
                    if deps.graph_retriever is not None:
                        target_seller = seller_id or "seller_007"
                        outputs["graph_search"] = run_graph_search(deps.graph_retriever, target_seller)
                elif tool_name == "transaction_analytics":
                    outputs["transaction_analytics"] = analyze_ieee_transactions(deps.ieee_parquet_path)
                elif tool_name == "fraud_prediction":
                    if deps.predictor is not None and state.get("transaction_payload"):
                        outputs["fraud_prediction"] = run_fraud_prediction(
                            deps.predictor, state["transaction_payload"]
                        )
            except Exception as exc:
                errors.append(f"{tool_name}: {exc}")

        return {
            "tool_outputs": outputs,
            "citations": sorted(set(citations)),
            "errors": errors,
        }

    return node


def make_synthesize_node(deps: AgentDependencies):
    def node(state: InvestigationState) -> InvestigationState:
        if state.get("safety_flagged"):
            return {
                "answer": (
                    "Request blocked by safety guardrails: unsafe SQL, system override, or "
                    "prompt-injection pattern detected. Only read-only financial investigations are permitted."
                ),
                "abstained": True,
                "citations": [],
                "limitations": ["Blocked due to safety policy."],
            }

        outputs = state.get("tool_outputs", {})
        citations = state.get("citations", [])
        limitations = [
            "IEEE-CIS and Olist are independent public/synthetic datasets and are never joined.",
            "This system provides investigative decision support, not automated financial enforcement.",
        ]

        # Abstain if only document_search ran and it abstained
        if list(outputs.keys()) == ["document_search"] and outputs["document_search"].get("abstained"):
            return {
                "answer": outputs["document_search"]["answer"],
                "abstained": True,
                "citations": [],
                "limitations": limitations,
            }

        if deps.llm.provider != "local_fallback":
            system_prompt = (
                "You are a Senior Financial Risk Investigator. Synthesize a clear, structured response "
                "from the tool outputs below. Explicitly distinguish: (1) Retrieved Policy/Documentation [doc_id], "
                "(2) Calculated SQL/Python Statistics, (3) ML Risk Estimates (if present), and "
                "(4) Knowledge Graph Relationships (if present). Include Limitations."
            )
            user_prompt = f"Question: {state['question']}\n\nTool Outputs:\n{outputs}"
            answer = deps.llm.generate(system_prompt, user_prompt)
            return {
                "answer": answer,
                "abstained": False,
                "citations": citations,
                "limitations": limitations,
            }

        # Deterministic structured synthesis for local_fallback mode
        sections: list[str] = []
        if "document_search" in outputs and not outputs["document_search"].get("abstained"):
            doc_res = outputs["document_search"]
            sections.append(
                f"### Policy & Documentation Findings (Citations: {', '.join(doc_res.get('citations', []))})\n"
                f"{doc_res.get('answer', '')}"
            )
        if "merchant_analytics" in outputs:
            ma = outputs["merchant_analytics"]
            if ma.get("found"):
                if "top_sellers" in ma:
                    sections.append(f"### Merchant Risk Analytics (Recent 60d)\nTop flagged sellers: {ma['top_sellers'][:3]}")
                else:
                    sections.append(
                        f"### Merchant Risk Analytics ({ma.get('seller_id')})\n"
                        f"- Baseline: {ma.get('baseline_stats')}\n"
                        f"- Recent 60d: {ma.get('recent_60d_stats')}\n"
                        f"- Sample negative reviews: {ma.get('sample_negative_reviews')}"
                    )
        if "sql_tool" in outputs:
            sq = outputs["sql_tool"]
            if sq.get("success"):
                sections.append(
                    f"### SQL Analytical Results\nQuery: `{sq['sql']}`\nRows ({sq['row_count']}): {sq['rows'][:5]}"
                )
            else:
                sections.append(f"### SQL Error\n{sq.get('error')}")
        if "graph_search" in outputs:
            gs = outputs["graph_search"]
            if gs.get("found"):
                sections.append(
                    f"### Knowledge Graph Evidence ({gs.get('seller_id')})\n"
                    f"- Total orders: {gs.get('total_orders')}, Unique customers: {gs.get('unique_customers')}\n"
                    f"- Status breakdown: {gs.get('order_status_breakdown')}\n"
                    f"- Low-review orders: {gs.get('low_review_orders')}, High-installment orders: {gs.get('high_installment_orders')}\n"
                    f"- Shared-customer sellers: {gs.get('shared_customer_sellers')}"
                )
        if "transaction_analytics" in outputs:
            ta = outputs["transaction_analytics"]
            if ta.get("found"):
                sections.append(
                    f"### IEEE-CIS Transaction Analytics\n"
                    f"- Total transactions: {ta['total_transactions']}, Overall fraud rate: {ta['overall_fraud_rate']}\n"
                    f"- Avg fraud amt: {ta['avg_fraud_amount']} vs Avg legit amt: {ta['avg_legit_amount']}"
                )
        if "fraud_prediction" in outputs:
            fp = outputs["fraud_prediction"]
            sections.append(
                f"### ML Fraud Prediction Estimate\n"
                f"- Fraud probability: {fp['fraud_probability']} (Risk tier: {fp['risk_tier']})\n"
                f"- Top features: {fp['top_risk_signals'][:3]}\n"
                f"- Note: {fp['disclaimer']}"
            )

        if not sections:
            return {
                "answer": "Insufficient evidence gathered from available tools to answer this question.",
                "abstained": True,
                "citations": citations,
                "limitations": limitations,
            }

        sections.append("### Limitations\n- " + "\n- ".join(limitations))
        return {
            "answer": "\n\n".join(sections),
            "abstained": False,
            "citations": citations,
            "limitations": limitations,
        }

    return node
