"""Escalation node: summarizes the issue for a human agent and hands off."""
from __future__ import annotations

from langchain_core.messages import AIMessage, SystemMessage
from langchain_openai import ChatOpenAI

from agentic.agents.state import AgentState
from agentic.llm_config import openai_client_kwargs
from agentic.logging_utils import log_event

MODEL_NAME = "gpt-4o-mini"

SUMMARY_PROMPT = SystemMessage(
    content=(
        "Summarize this support conversation in 2-3 sentences for a human support agent who is "
        "about to take over: what the customer needs, what's been tried/found so far, and why "
        "it couldn't be resolved automatically."
    )
)

_escalation_llm = None


def _get_llm():
    global _escalation_llm
    if _escalation_llm is None:
        _escalation_llm = ChatOpenAI(model=MODEL_NAME, temperature=0, **openai_client_kwargs())
    return _escalation_llm


def escalate(state: AgentState) -> dict:
    summary = _get_llm().invoke([SUMMARY_PROMPT, *state["messages"]]).content

    reply = AIMessage(
        content=(
            "I've escalated this to our support team so a specialist can help you further. "
            "They'll have the full context of our conversation."
        )
    )

    log_event(
        state["ticket_id"],
        "escalation_agent",
        summary=summary,
        issue_type=state.get("issue_type"),
    )

    return {"messages": [reply], "escalated": True, "resolution_summary": summary}
