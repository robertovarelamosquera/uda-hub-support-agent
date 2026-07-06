"""Unit tests for ticket bootstrap + short/long-term memory persistence. No network calls."""
from agentic.tools.memory_store import get_long_term_memory, get_ticket_history, save_long_term_memory
from agentic.tools.ticket_store import (
    append_message,
    get_or_create_ticket,
    get_or_create_user,
    update_ticket_status,
)


def test_get_or_create_user_is_idempotent(udahub_db):
    user_id = get_or_create_user("ext1", "Test User")
    same_user_id = get_or_create_user("ext1", "Test User")
    assert user_id == same_user_id


def test_ticket_history_and_status(udahub_db):
    user_id = get_or_create_user("ext1", "Test User")
    get_or_create_ticket("t1", user_id)
    append_message("t1", "user", "Hello, I can't log in")
    append_message("t1", "ai", "Try resetting your password.")
    update_ticket_status("t1", "resolved", main_issue_type="login")

    history = get_ticket_history(user_id)
    assert len(history) == 1
    assert history[0]["status"] == "resolved"
    assert history[0]["issue_type"] == "login"
    assert [m["role"] for m in history[0]["messages"]] == ["user", "ai"]


def test_ticket_history_excludes_current_ticket(udahub_db):
    user_id = get_or_create_user("ext1", "Test User")
    get_or_create_ticket("t1", user_id)
    get_or_create_ticket("t2", user_id)

    history = get_ticket_history(user_id, exclude_ticket_id="t2")
    assert [t["ticket_id"] for t in history] == ["t1"]


def test_long_term_memory_roundtrip(udahub_db):
    user_id = get_or_create_user("ext1", "Test User")
    save_long_term_memory(user_id, "preference", "Prefers email over push notifications.")
    save_long_term_memory(user_id, "resolution", "Resolved a login issue via password reset.")

    memories = get_long_term_memory(user_id)
    assert len(memories) == 2
    assert {m["memory_type"] for m in memories} == {"preference", "resolution"}
