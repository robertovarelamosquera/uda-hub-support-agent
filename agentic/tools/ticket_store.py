"""Ticket/user bootstrap and message persistence against udahub.db.

Used by the load_context/finalize graph nodes to keep the durable udahub record
of a ticket in sync with what happens inside the (checkpointed) LangGraph state.
"""
from __future__ import annotations

import uuid
from typing import Optional

from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from agentic.db import get_udahub_engine
from data.models import udahub


def get_or_create_user(
    external_user_id: str,
    user_name: str,
    account_id: str = "cultpass",
    engine: Engine | None = None,
) -> str:
    """Returns the udahub internal user_id, creating the User row if needed."""
    session = sessionmaker(bind=engine or get_udahub_engine())()
    try:
        user = (
            session.query(udahub.User)
            .filter_by(account_id=account_id, external_user_id=external_user_id)
            .first()
        )
        if user:
            return user.user_id

        user = udahub.User(
            user_id=str(uuid.uuid4()),
            account_id=account_id,
            external_user_id=external_user_id,
            user_name=user_name,
        )
        session.add(user)
        session.commit()
        return user.user_id
    finally:
        session.close()


def get_or_create_ticket(
    ticket_id: str,
    user_id: str,
    account_id: str = "cultpass",
    channel: str = "chat",
    engine: Engine | None = None,
) -> str:
    """Ensures a Ticket + TicketMetadata row exists for this ticket_id (used as the
    thread_id), returning the ticket_id. Idempotent — safe to call every turn."""
    session = sessionmaker(bind=engine or get_udahub_engine())()
    try:
        ticket = session.query(udahub.Ticket).filter_by(ticket_id=ticket_id).first()
        if ticket:
            return ticket.ticket_id

        ticket = udahub.Ticket(
            ticket_id=ticket_id,
            account_id=account_id,
            user_id=user_id,
            channel=channel,
        )
        metadata = udahub.TicketMetadata(
            ticket_id=ticket_id,
            status="open",
            main_issue_type=None,
            tags=None,
        )
        session.add_all([ticket, metadata])
        session.commit()
        return ticket.ticket_id
    finally:
        session.close()


def append_message(
    ticket_id: str, role: str, content: str, engine: Engine | None = None
) -> None:
    session = sessionmaker(bind=engine or get_udahub_engine())()
    try:
        session.add(
            udahub.TicketMessage(
                message_id=str(uuid.uuid4()),
                ticket_id=ticket_id,
                role=role,
                content=content,
            )
        )
        session.commit()
    finally:
        session.close()


def update_ticket_status(
    ticket_id: str,
    status: str,
    main_issue_type: Optional[str] = None,
    engine: Engine | None = None,
) -> None:
    session = sessionmaker(bind=engine or get_udahub_engine())()
    try:
        metadata = (
            session.query(udahub.TicketMetadata).filter_by(ticket_id=ticket_id).first()
        )
        if metadata:
            metadata.status = status
            if main_issue_type:
                metadata.main_issue_type = main_issue_type
            session.commit()
    finally:
        session.close()
