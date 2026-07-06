"""UDA-Hub orchestration graph, built from scratch with LangGraph's StateGraph.

Flow: load_context -> classify -> {ops | resolver | escalate} -> finalize -> END
(resolver has its own conditional edge to escalate on low confidence)

See agentic/design/architecture.md for the full design writeup.
"""
from __future__ import annotations

import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from agentic.agents.classifier_agent import classify
from agentic.agents.escalation_agent import escalate
from agentic.agents.memory_agent import finalize, load_context
from agentic.agents.ops_agent import run_ops_agent
from agentic.agents.resolver_agent import resolve
from agentic.agents.state import AgentState
from agentic.db import SOLUTION_ROOT

CHECKPOINT_DB_PATH = SOLUTION_ROOT / "data" / "core" / "checkpoints.db"


def _route_after_classify(state: AgentState) -> str:
    return state.get("route", "escalate")


def _route_after_resolve(state: AgentState) -> str:
    return "finalize" if state.get("route") == "knowledge" else "escalate"


def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("load_context", load_context)
    graph.add_node("classify", classify)
    graph.add_node("resolver", resolve)
    graph.add_node("ops", run_ops_agent)
    graph.add_node("escalate", escalate)
    graph.add_node("finalize", finalize)

    graph.set_entry_point("load_context")
    graph.add_edge("load_context", "classify")
    graph.add_conditional_edges(
        "classify",
        _route_after_classify,
        {"ops": "ops", "knowledge": "resolver", "escalate": "escalate"},
    )
    graph.add_conditional_edges(
        "resolver", _route_after_resolve, {"finalize": "finalize", "escalate": "escalate"}
    )
    graph.add_edge("ops", "finalize")
    graph.add_edge("escalate", "finalize")
    graph.add_edge("finalize", END)

    return graph


def build_orchestrator():
    CHECKPOINT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(CHECKPOINT_DB_PATH), check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    return build_graph().compile(checkpointer=checkpointer)


orchestrator = build_orchestrator()
