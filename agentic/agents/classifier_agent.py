"""Classifier node: reads the ticket and decides issue_type/urgency/route."""
from __future__ import annotations

from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI

from agentic.agents.state import AgentState, ClassificationResult
from agentic.llm_config import openai_client_kwargs
from agentic.logging_utils import log_event

MODEL_NAME = "gpt-4o-mini"

CLASSIFIER_PROMPT = SystemMessage(
    content=(
        "You are the routing classifier for UDA-Hub, CultPass's support system. Read the "
        "customer's message(s) and classify the ticket. Be decisive: if the customer wants "
        "something done to their account (cancel/pause/reactivate subscription, cancel a "
        "reservation, check account status), route to 'ops'. If they're asking a question "
        "answerable from support documentation, route to 'knowledge'. If they explicitly ask "
        "for a human, express serious frustration at not getting help, or send abusive/off-topic "
        "content, route to 'escalate'."
    )
)

_classifier_llm = None


def _get_llm():
    global _classifier_llm
    if _classifier_llm is None:
        _classifier_llm = ChatOpenAI(
            model=MODEL_NAME, temperature=0, **openai_client_kwargs()
        ).with_structured_output(ClassificationResult)
    return _classifier_llm


def classify(state: AgentState) -> dict:
    result: ClassificationResult = _get_llm().invoke(
        [CLASSIFIER_PROMPT, *state["messages"]]
    )

    log_event(
        state["ticket_id"],
        "classifier_agent",
        issue_type=result.issue_type,
        urgency=result.urgency,
        route=result.route,
    )

    return {
        "issue_type": result.issue_type,
        "urgency": result.urgency,
        "route": result.route,
    }
