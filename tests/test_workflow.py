"""End-to-end graph tests: resolution, escalation, tool-routed ops, and memory
persistence across tickets. These make real LLM/embedding calls and are skipped
without a live OPENAI_API_KEY.
"""
import sqlite3

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

import agentic.tools.knowledge_tools as knowledge_tools
from agentic.tools.memory_store import get_long_term_memory
from agentic.tools.ticket_store import get_or_create_user
from agentic.workflow import build_graph
from tests.conftest import requires_openai_key


def _fresh_orchestrator(tmp_path):
    # Each test gets its own checkpoint DB, and the module-level KB embedding
    # index cache is reset so it rebuilds against this test's udahub_db fixture
    # instead of whatever DB an earlier test in this session pointed it at.
    knowledge_tools._default_index = None
    conn = sqlite3.connect(str(tmp_path / "checkpoints_test.db"), check_same_thread=False)
    return build_graph().compile(checkpointer=SqliteSaver(conn))


@requires_openai_key
def test_resolves_via_knowledge_base(cultpass_db, udahub_db, tmp_path):
    orchestrator = _fresh_orchestrator(tmp_path)
    config = {"configurable": {"thread_id": "wf-resolve-1"}}

    result = orchestrator.invoke(
        {
            "messages": [{"role": "human", "content": "I can't log in, it says wrong password"}],
            "external_user_id": "user_active",
            "account_id": "cultpass",
        },
        config=config,
    )

    assert result["route"] == "knowledge"
    assert not result.get("escalated")
    assert result["confidence"] >= 0.6


@requires_openai_key
def test_escalates_when_no_relevant_knowledge(cultpass_db, udahub_db, tmp_path):
    orchestrator = _fresh_orchestrator(tmp_path)
    config = {"configurable": {"thread_id": "wf-escalate-1"}}

    result = orchestrator.invoke(
        {
            "messages": [
                {
                    "role": "human",
                    "content": "What's the capital of a country that doesn't sell CultPass?",
                }
            ],
            "external_user_id": "user_active",
            "account_id": "cultpass",
        },
        config=config,
    )

    assert result["escalated"] is True
    assert result["resolution_summary"]


@requires_openai_key
def test_routes_to_ops_and_cancels_subscription(cultpass_db, udahub_db, tmp_path):
    orchestrator = _fresh_orchestrator(tmp_path)
    config = {"configurable": {"thread_id": "wf-ops-1"}}

    result = orchestrator.invoke(
        {
            "messages": [{"role": "human", "content": "Please cancel my CultPass subscription."}],
            "external_user_id": "user_active",
            "account_id": "cultpass",
        },
        config=config,
    )

    assert result["route"] == "ops"

    from agentic.tools.cultpass_tools import lookup_account

    account = lookup_account.invoke({"external_user_id": "user_active"})
    assert account["subscription"]["status"] == "cancelled"


@requires_openai_key
def test_long_term_memory_persists_across_tickets(cultpass_db, udahub_db, tmp_path):
    orchestrator = _fresh_orchestrator(tmp_path)

    orchestrator.invoke(
        {
            "messages": [{"role": "human", "content": "I can't log in, forgot my password"}],
            "external_user_id": "user_active",
            "account_id": "cultpass",
        },
        config={"configurable": {"thread_id": "wf-mem-1"}},
    )

    user_id = get_or_create_user("user_active", "user_active")
    memories = get_long_term_memory(user_id)
    assert len(memories) >= 1

    # a second, brand-new ticket for the same user should load that history
    second = orchestrator.invoke(
        {
            "messages": [{"role": "human", "content": "Hi again, quick question"}],
            "external_user_id": "user_active",
            "account_id": "cultpass",
        },
        config={"configurable": {"thread_id": "wf-mem-2"}},
    )
    system_messages = [m.content for m in second["messages"] if m.type == "system"]
    assert any("prior" in s.lower() or "resolution" in s.lower() for s in system_messages)
