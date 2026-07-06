"""Unit tests for the CultPass support-operation tools. No network calls."""
from agentic.tools.cultpass_tools import cancel_reservation, lookup_account, manage_subscription


def test_lookup_account_found(cultpass_db):
    result = lookup_account.invoke({"external_user_id": "user_active"})
    assert result["user_id"] == "user_active"
    assert result["subscription"]["status"] == "active"
    assert len(result["upcoming_reservations"]) == 1
    assert result["upcoming_reservations"][0]["reservation_id"] == "res1"


def test_lookup_account_not_found(cultpass_db):
    result = lookup_account.invoke({"external_user_id": "ghost"})
    assert "error" in result


def test_manage_subscription_cancel_success(cultpass_db):
    result = manage_subscription.invoke({"external_user_id": "user_active", "action": "cancel"})
    assert result["new_status"] == "cancelled"
    assert result["action"] == "cancel"


def test_manage_subscription_invalid_transition(cultpass_db):
    # user_cancelled's subscription is already cancelled
    result = manage_subscription.invoke(
        {"external_user_id": "user_cancelled", "action": "cancel"}
    )
    assert "error" in result


def test_manage_subscription_reactivate(cultpass_db):
    result = manage_subscription.invoke(
        {"external_user_id": "user_cancelled", "action": "reactivate"}
    )
    assert result["new_status"] == "active"


def test_manage_subscription_unknown_account(cultpass_db):
    result = manage_subscription.invoke({"external_user_id": "ghost", "action": "cancel"})
    assert "error" in result


def test_cancel_reservation_default_soonest(cultpass_db):
    result = cancel_reservation.invoke({"external_user_id": "user_active"})
    assert result["reservation_id"] == "res1"
    assert result["new_status"] == "cancelled"


def test_cancel_reservation_invalid_id(cultpass_db):
    result = cancel_reservation.invoke(
        {"external_user_id": "user_active", "reservation_id": "does-not-exist"}
    )
    assert "error" in result


def test_cancel_reservation_none_active(cultpass_db):
    cancel_reservation.invoke({"external_user_id": "user_active"})  # cancel the only one
    result = cancel_reservation.invoke({"external_user_id": "user_active"})
    assert "error" in result
