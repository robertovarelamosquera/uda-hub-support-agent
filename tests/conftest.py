"""Shared fixtures: temp SQLite DBs seeded with known rows, isolated from the
real data/*.db files via env-var overrides (see agentic/db.py)."""
import os
from datetime import datetime, timedelta

import pytest
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from data.models import cultpass, udahub

load_dotenv()

requires_openai_key = pytest.mark.skipif(
    not (os.environ.get("OPENAI_API_KEY") or os.environ.get("VOCAREUM_API_KEY")),
    reason="requires a live OPENAI_API_KEY or VOCAREUM_API_KEY",
)


@pytest.fixture
def cultpass_db(tmp_path, monkeypatch):
    db_path = tmp_path / "cultpass_test.db"
    engine = create_engine(f"sqlite:///{db_path}")
    cultpass.Base.metadata.create_all(engine)

    session = sessionmaker(bind=engine)()
    try:
        experience = cultpass.Experience(
            experience_id="exp1",
            title="Test Museum Visit",
            description="A test experience.",
            location="Test City",
            when=datetime.now() + timedelta(days=1),
            slots_available=5,
            is_premium=False,
        )
        user_active = cultpass.User(
            user_id="user_active",
            full_name="Active User",
            email="active@test.com",
            is_blocked=False,
        )
        sub_active = cultpass.Subscription(
            subscription_id="sub_active",
            user_id="user_active",
            status="active",
            tier="basic",
            monthly_quota=4,
        )
        user_cancelled = cultpass.User(
            user_id="user_cancelled",
            full_name="Cancelled User",
            email="cancelled@test.com",
            is_blocked=True,
        )
        sub_cancelled = cultpass.Subscription(
            subscription_id="sub_cancelled",
            user_id="user_cancelled",
            status="cancelled",
            tier="premium",
            monthly_quota=4,
        )
        reservation = cultpass.Reservation(
            reservation_id="res1",
            user_id="user_active",
            experience_id="exp1",
            status="reserved",
        )
        session.add_all(
            [experience, user_active, sub_active, user_cancelled, sub_cancelled, reservation]
        )
        session.commit()
    finally:
        session.close()

    monkeypatch.setenv("CULTPASS_DB_PATH", str(db_path))
    return db_path


@pytest.fixture
def udahub_db(tmp_path, monkeypatch):
    db_path = tmp_path / "udahub_test.db"
    engine = create_engine(f"sqlite:///{db_path}")
    udahub.Base.metadata.create_all(engine)

    session = sessionmaker(bind=engine)()
    try:
        account = udahub.Account(account_id="cultpass", account_name="CultPass Card")
        articles = [
            udahub.Knowledge(
                article_id="a1",
                account_id="cultpass",
                title="Login Issues",
                content="If you can't log in, tap 'Forgot Password' on the login screen and reset it.",
                tags="login, password",
            ),
            udahub.Knowledge(
                article_id="a2",
                account_id="cultpass",
                title="Billing Questions",
                content="You can update your payment method under My Account > Payment Methods.",
                tags="billing, payment",
            ),
        ]
        session.add(account)
        session.add_all(articles)
        session.commit()
    finally:
        session.close()

    monkeypatch.setenv("UDAHUB_DB_PATH", str(db_path))
    return db_path
