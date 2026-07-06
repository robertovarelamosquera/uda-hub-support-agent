# reset_udahub.py
import os
from sqlalchemy import create_engine, Engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.ext.declarative import declarative_base
from contextlib import contextmanager
from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph


Base = declarative_base()

def reset_db(db_path: str, echo: bool = True):
    """Drops the existing udahub.db file and recreates all tables."""

    # Remove the file if it exists
    if os.path.exists(db_path):
        os.remove(db_path)
        print(f"✅ Removed existing {db_path}")

    # Create a new engine and recreate tables
    engine = create_engine(f"sqlite:///{db_path}", echo=echo)
    Base.metadata.create_all(engine)
    print(f"✅ Recreated {db_path} with fresh schema")


@contextmanager
def get_session(engine: Engine):
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        yield session
        session.commit()
    except:
        session.rollback()
        raise
    finally:
        session.close()


def model_to_dict(instance):
    """Convert a SQLAlchemy model instance to a dictionary."""
    return {
        column.name: getattr(instance, column.name)
        for column in instance.__table__.columns
    }

def chat_interface(
    agent: CompiledStateGraph,
    ticket_id: str,
    external_user_id: str,
    account_id: str = "cultpass",
):
    """Simple while-True chat loop against a compiled UDA-Hub graph.

    `ticket_id` doubles as the LangGraph `thread_id` (session/short-term memory
    key). `external_user_id`/`account_id` are sent on every turn — load_context
    resolves/creates the corresponding udahub records idempotently, so it's safe
    whether this is a brand-new ticket or one resumed from a previous run.
    """
    print(
        f"Assistant: Hi! You're chatting as CultPass user '{external_user_id}' "
        f"(ticket {ticket_id}). Type 'quit' to exit."
    )
    while True:
        user_input = input("User: ")
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Assistant: Goodbye!")
            break

        trigger = {
            "messages": [HumanMessage(content=user_input)],
            "external_user_id": external_user_id,
            "account_id": account_id,
        }
        config = {
            "configurable": {
                "thread_id": ticket_id,
            }
        }

        result = agent.invoke(input=trigger, config=config)
        print("Assistant:", result["messages"][-1].content)