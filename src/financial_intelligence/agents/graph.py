"""Compiled LangGraph StateGraph for financial risk investigations."""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from financial_intelligence.agents.nodes import (
    AgentDependencies,
    make_execute_tools_node,
    make_safety_and_classify_node,
    make_synthesize_node,
)
from financial_intelligence.agents.state import InvestigationState


def build_investigation_graph(deps: AgentDependencies):
    graph = StateGraph(InvestigationState)

    graph.add_node("classify", make_safety_and_classify_node())
    graph.add_node("execute_tools", make_execute_tools_node(deps))
    graph.add_node("synthesize", make_synthesize_node(deps))

    graph.set_entry_point("classify")

    def _route_after_classify(state: InvestigationState) -> str:
        if state.get("safety_flagged"):
            return "synthesize"
        return "execute_tools"

    graph.add_conditional_edges(
        "classify",
        _route_after_classify,
        {
            "synthesize": "synthesize",
            "execute_tools": "execute_tools",
        },
    )
    graph.add_edge("execute_tools", "synthesize")
    graph.add_edge("synthesize", END)

    return graph.compile()
