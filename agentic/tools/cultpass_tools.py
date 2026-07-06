"""Support-operation tools that abstract read/write access to cultpass.db.

Each tool returns a plain, JSON-serializable dict — either the requested data or
`{"error": "..."}` — rather than raising, so a tool-calling agent can react to a
failure (e.g. "no account found") instead of the graph crashing.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional

from langchain_core.tools import tool
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from agentic.db import get_cultpass_engine
from data.models import cultpass

_VALID_TRANSITIONS = {
    "cancel": {"from": {"active", "paused"}, "to_status": "cancelled"},
    "pause": {"from": {"active"}, "to_status": "paused"},
    "reactivate": {"from": {"paused", "cancelled"}, "to_status": "active"},
}


def _open_session(engine: Engine | None):
    return sessionmaker(bind=engine or get_cultpass_engine())()


@tool
def lookup_account(external_user_id: str) -> dict:
    """Look up a CultPass user's profile, subscription (status/tier/quota), and
    upcoming reservations. Always call this before taking any account action so
    you know the current state."""
    session = _open_session(None)
    try:
        user = session.query(cultpass.User).filter_by(user_id=external_user_id).first()
        if not user:
            return {"error": f"No CultPass account found for user id '{external_user_id}'."}

        sub = user.subscription
        upcoming = [
            {
                "reservation_id": r.reservation_id,
                "experience_title": r.experience.title,
                "when": r.experience.when.isoformat(),
                "status": r.status,
            }
            for r in user.reservations
            if r.status == "reserved"
        ]
        return {
            "user_id": user.user_id,
            "full_name": user.full_name,
            "email": user.email,
            "is_blocked": user.is_blocked,
            "subscription": {
                "status": sub.status,
                "tier": sub.tier,
                "monthly_quota": sub.monthly_quota,
            }
            if sub
            else None,
            "upcoming_reservations": upcoming,
        }
    except Exception as exc:  # defensive: surface as tool error, not a crash
        return {"error": str(exc)}
    finally:
        session.close()


@tool
def manage_subscription(
    external_user_id: str, action: Literal["cancel", "pause", "reactivate"]
) -> dict:
    """Cancel, pause, or reactivate a CultPass user's subscription. Validates that
    the subscription's current status allows the requested transition before
    applying it (e.g. you can't cancel an already-cancelled subscription)."""
    session = _open_session(None)
    try:
        user = session.query(cultpass.User).filter_by(user_id=external_user_id).first()
        if not user:
            return {"error": f"No CultPass account found for user id '{external_user_id}'."}

        sub = user.subscription
        if not sub:
            return {"error": f"User '{external_user_id}' has no subscription to manage."}

        rule = _VALID_TRANSITIONS[action]
        if sub.status not in rule["from"]:
            return {
                "error": (
                    f"Cannot {action} a subscription with status '{sub.status}'. "
                    f"Valid current statuses for this action: {sorted(rule['from'])}."
                )
            }

        sub.status = rule["to_status"]
        if action == "cancel":
            sub.ended_at = datetime.now(timezone.utc)
        elif action == "reactivate":
            sub.ended_at = None
        session.commit()

        return {
            "user_id": user.user_id,
            "subscription_id": sub.subscription_id,
            "new_status": sub.status,
            "action": action,
        }
    except Exception as exc:
        session.rollback()
        return {"error": str(exc)}
    finally:
        session.close()


@tool
def cancel_reservation(
    external_user_id: str, reservation_id: Optional[str] = None
) -> dict:
    """Cancel a reserved CultPass experience for a user, freeing the slot back to
    the experience's availability. If reservation_id is omitted, cancels the
    user's soonest upcoming reservation. Validates the reservation belongs to
    this user and is currently active before cancelling."""
    session = _open_session(None)
    try:
        user = session.query(cultpass.User).filter_by(user_id=external_user_id).first()
        if not user:
            return {"error": f"No CultPass account found for user id '{external_user_id}'."}

        upcoming = [r for r in user.reservations if r.status == "reserved"]
        if reservation_id:
            reservation = next(
                (r for r in upcoming if r.reservation_id == reservation_id), None
            )
            if not reservation:
                return {
                    "error": f"No active reservation '{reservation_id}' found for this user."
                }
        else:
            if not upcoming:
                return {"error": "This user has no active reservations to cancel."}
            reservation = sorted(upcoming, key=lambda r: r.experience.when)[0]

        reservation.status = "cancelled"
        reservation.experience.slots_available += 1
        session.commit()

        return {
            "reservation_id": reservation.reservation_id,
            "experience_title": reservation.experience.title,
            "new_status": reservation.status,
        }
    except Exception as exc:
        session.rollback()
        return {"error": str(exc)}
    finally:
        session.close()


CULTPASS_TOOLS = [lookup_account, manage_subscription, cancel_reservation]
