"""Shared graph state and structured-output schemas for the UDA-Hub agents.

See agentic/design/architecture.md for how these fields flow through the graph.
"""
from __future__ import annotations

from typing import Annotated, Literal, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]

    ticket_id: str
    account_id: str
    external_user_id: str
    user_id: str

    issue_type: Optional[str]
    urgency: Optional[str]
    route: Optional[Literal["ops", "knowledge", "escalate"]]

    retrieved_articles: list[dict]
    confidence: Optional[float]

    escalated: bool
    resolution_summary: Optional[str]


class ClassificationResult(BaseModel):
    issue_type: str = Field(
        description=(
            "Short category for the ticket, e.g. 'login', 'billing', 'subscription', "
            "'reservation', 'account_management', 'technical', 'privacy', 'other'."
        )
    )
    urgency: Literal["low", "medium", "high"] = Field(
        description="How urgent this ticket is for the customer."
    )
    route: Literal["ops", "knowledge", "escalate"] = Field(
        description=(
            "'ops' if the customer is asking to perform an account action (cancel/pause/"
            "reactivate subscription, cancel a reservation, look up account status). "
            "'knowledge' if it's an informational question that can be answered from support "
            "articles. 'escalate' if the customer explicitly asks for a human, expresses being "
            "unable to get help, or the message is abusive/out of scope."
        )
    )


class ResolverResult(BaseModel):
    answer: str = Field(
        description="The answer to give the customer, grounded only in the retrieved articles."
    )
    confidence: float = Field(
        description=(
            "0-1: how directly the retrieved articles address this specific question. "
            "Low if the articles are only tangentially related."
        ),
        ge=0.0,
        le=1.0,
    )
