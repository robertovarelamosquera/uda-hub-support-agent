"""Ops node: a ReAct sub-agent scoped to the CultPass account-operation tools.

Using `create_agent` for this one specialized node inside the hand-built StateGraph
is compositional (a bounded tool-call loop for a single task), not the
single-react-agent-as-the-whole-orchestrator pattern the starter sample used.
"""
from __future__ import annotations

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI

from agentic.agents.state import AgentState
from agentic.llm_config import openai_client_kwargs
from agentic.logging_utils import log_event
from agentic.tools.cultpass_tools import CULTPASS_TOOLS

MODEL_NAME = "gpt-4o-mini"

_ops_agent = None


def _get_agent():
    global _ops_agent
    if _ops_agent is None:
        _ops_agent = create_agent(
            model=ChatOpenAI(model=MODEL_NAME, temperature=0, **openai_client_kwargs()),
            tools=CULTPASS_TOOLS,
        )
    return _ops_agent


def run_ops_agent(state: AgentState) -> dict:
    external_user_id = state["external_user_id"]
    prompt = SystemMessage(
        content=(
            f"You are the CultPass account operations agent. The customer's CultPass user id "
            f"is '{external_user_id}' — use it as external_user_id in every tool call. Perform "
            "the requested account action using your tools, then explain clearly what happened. "
            "If a tool returns an error, relay it plainly to the customer and suggest next steps."
        )
    )
    result = _get_agent().invoke({"messages": [prompt, *state["messages"]]})
    reply = result["messages"][-1]

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    log_event(
        state["ticket_id"],
        "ops_agent",
        tool_calls_count=len(tool_messages),
        tools_used=[m.name for m in tool_messages],
    )

    return {"messages": [AIMessage(content=reply.content)]}
