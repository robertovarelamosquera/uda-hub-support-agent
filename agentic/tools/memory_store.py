"""Long-term (cross-session) memory + ticket history, backed by udahub.db.

Short-term/session memory is handled separately by the LangGraph SqliteSaver
checkpointer (see workflow.py) — this module is the persistent, per-user store
that survives across different tickets/threads entirely.
"""
from __future__ import annotations

import uuid
from typing import Optional

from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from agentic.db import get_udahub_engine
from data.models import udahub


def get_ticket_history(
    user_id: str,
    account_id: str = "cultpass",
    engine: Engine | None = None,
    exclude_ticket_id: Optional[str] = None,
) -> list[dict]:
    """Past tickets (with messages) for a udahub user_id, most recent first."""
    session = sessionmaker(bind=engine or get_udahub_engine())()
    try:
        tickets = (
            session.query(udahub.Ticket)
            .filter_by(user_id=user_id, account_id=account_id)
            .order_by(udahub.Ticket.created_at.desc())
            .all()
        )
        history = []
        for ticket in tickets:
            if exclude_ticket_id and ticket.ticket_id == exclude_ticket_id:
                continue
            history.append(
                {
                    "ticket_id": ticket.ticket_id,
                    "status": ticket.ticket_metadata.status
                    if ticket.ticket_metadata
                    else None,
                    "issue_type": ticket.ticket_metadata.main_issue_type
                    if ticket.ticket_metadata
                    else None,
                    "messages": [
                        {"role": m.role.value, "content": m.content}
                        for m in ticket.messages
                    ],
                }
            )
        return history
    finally:
        session.close()


def get_long_term_memory(
    user_id: str, account_id: str = "cultpass", engine: Engine | None = None
) -> list[dict]:
    session = sessionmaker(bind=engine or get_udahub_engine())()
    try:
        rows = (
            session.query(udahub.CustomerMemory)
            .filter_by(user_id=user_id, account_id=account_id)
            .order_by(udahub.CustomerMemory.created_at.desc())
            .all()
        )
        return [{"memory_type": r.memory_type, "content": r.content} for r in rows]
    finally:
        session.close()


def save_long_term_memory(
    user_id: str,
    memory_type: str,
    content: str,
    account_id: str = "cultpass",
    engine: Engine | None = None,
) -> None:
    session = sessionmaker(bind=engine or get_udahub_engine())()
    try:
        session.add(
            udahub.CustomerMemory(
                memory_id=str(uuid.uuid4()),
                account_id=account_id,
                user_id=user_id,
                memory_type=memory_type,
                content=content,
            )
        )
        session.commit()
    finally:
        session.close()
