"""Resolver node: RAG over the knowledge base, with confidence-gated escalation.

See agentic/design/rag.md for the retrieval/confidence design.
"""
from __future__ import annotations

from langchain_core.messages import AIMessage, SystemMessage
from langchain_openai import ChatOpenAI

from agentic.agents.state import AgentState, ResolverResult
from agentic.llm_config import openai_client_kwargs
from agentic.logging_utils import log_event
from agentic.tools.knowledge_tools import MIN_SIMILARITY, retrieve_knowledge

MODEL_NAME = "gpt-4o-mini"
CONFIDENCE_THRESHOLD = 0.6

_resolver_llm = None


def _get_llm():
    global _resolver_llm
    if _resolver_llm is None:
        _resolver_llm = ChatOpenAI(
            model=MODEL_NAME, temperature=0, **openai_client_kwargs()
        ).with_structured_output(ResolverResult)
    return _resolver_llm


def _latest_user_text(state: AgentState) -> str:
    for msg in reversed(state["messages"]):
        if msg.type == "human":
            return msg.content
    return state["messages"][-1].content if state["messages"] else ""


def resolve(state: AgentState) -> dict:
    ticket_id = state["ticket_id"]
    query = _latest_user_text(state)
    articles = retrieve_knowledge(query, top_k=3)

    if not articles or articles[0]["score"] < MIN_SIMILARITY:
        log_event(
            ticket_id,
            "resolver_agent",
            outcome="no_relevant_knowledge",
            top_score=articles[0]["score"] if articles else None,
        )
        return {"retrieved_articles": articles, "confidence": 0.0, "route": "escalate"}

    context = "\n\n".join(f"### {a['title']}\n{a['content']}" for a in articles)
    prompt = SystemMessage(
        content=(
            "Answer the customer's question using ONLY the knowledge base articles below. "
            "Do not invent policy or details not present in the articles. If the articles "
            "don't fully answer the question, say so honestly in your confidence score.\n\n"
            + context
        )
    )
    result: ResolverResult = _get_llm().invoke([prompt, *state["messages"]])

    top_similarity = articles[0]["score"]
    final_confidence = 0.5 * top_similarity + 0.5 * result.confidence
    route = "knowledge" if final_confidence >= CONFIDENCE_THRESHOLD else "escalate"

    log_event(
        ticket_id,
        "resolver_agent",
        top_score=top_similarity,
        llm_confidence=result.confidence,
        final_confidence=final_confidence,
        route=route,
    )

    update: dict = {
        "retrieved_articles": articles,
        "confidence": final_confidence,
        "route": route,
    }
    if route == "knowledge":
        update["messages"] = [AIMessage(content=result.answer)]
    return update
