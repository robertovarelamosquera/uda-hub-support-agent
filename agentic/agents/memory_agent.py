"""load_context / finalize nodes: bootstrap ticket + memory, persist the outcome.

These are the entry and exit points of every turn. `messages` accumulates across
the whole checkpointed session, so both nodes only ever touch the *last* message
of the relevant role for this turn — not the full history — to avoid re-writing
already-persisted turns back to udahub.db on every subsequent turn.
"""
from __future__ import annotations

from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnableConfig

from agentic.agents.state import AgentState
from agentic.logging_utils import log_event
from agentic.tools.memory_store import (
    get_long_term_memory,
    get_ticket_history,
    save_long_term_memory,
)
from agentic.tools.ticket_store import (
    append_message,
    get_or_create_ticket,
    get_or_create_user,
    update_ticket_status,
)


def _last_message_of_type(state: AgentState, msg_type: str):
    for msg in reversed(state["messages"]):
        if msg.type == msg_type:
            return msg
    return None


def load_context(state: AgentState, config: RunnableConfig) -> dict:
    # thread_id doubles as ticket_id (see agentic/design/architecture.md) -- pulled from
    # the checkpointer config rather than requiring callers to also pass it in state.
    ticket_id = config["configurable"]["thread_id"]
    account_id = state.get("account_id", "cultpass")
    external_user_id = state["external_user_id"]

    # Real display name isn't known until an account lookup happens; external_user_id
    # is an adequate placeholder label for the udahub User row.
    user_id = get_or_create_user(
        external_user_id, user_name=external_user_id, account_id=account_id
    )
    get_or_create_ticket(ticket_id, user_id, account_id=account_id)

    latest_human = _last_message_of_type(state, "human")
    if latest_human:
        append_message(ticket_id, "user", latest_human.content)

    history = get_ticket_history(user_id, account_id=account_id, exclude_ticket_id=ticket_id)
    memories = get_long_term_memory(user_id, account_id=account_id)

    context_lines = []
    if memories:
        context_lines.append("Known customer context from prior sessions:")
        context_lines += [f"- ({m['memory_type']}) {m['content']}" for m in memories]
    if history:
        context_lines.append(f"This customer has {len(history)} prior ticket(s) on file.")

    log_event(
        ticket_id,
        "load_context",
        user_id=user_id,
        prior_tickets=len(history),
        memories=len(memories),
    )

    update: dict = {"ticket_id": ticket_id, "account_id": account_id, "user_id": user_id}
    if context_lines:
        update["messages"] = [SystemMessage(content="\n".join(context_lines))]
    return update


def finalize(state: AgentState) -> dict:
    ticket_id = state["ticket_id"]
    account_id = state.get("account_id", "cultpass")

    ai_reply = _last_message_of_type(state, "ai")
    if ai_reply:
        append_message(ticket_id, "ai", ai_reply.content)

    status = "escalated" if state.get("escalated") else "resolved"
    update_ticket_status(ticket_id, status, main_issue_type=state.get("issue_type"))

    if state.get("escalated") and state.get("resolution_summary"):
        save_long_term_memory(
            state["user_id"], "resolution", state["resolution_summary"], account_id=account_id
        )
    elif ai_reply:
        save_long_term_memory(
            state["user_id"],
            "resolution",
            f"Resolved a '{state.get('issue_type', 'general')}' issue: {ai_reply.content[:200]}",
            account_id=account_id,
        )

    log_event(ticket_id, "finalize", status=status)
    return {}
