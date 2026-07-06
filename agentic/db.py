"""Database path/engine resolution, shared by tools and agents.

Paths are resolved relative to this file (not the process cwd) so tools work the
same whether invoked from a notebook, `03_agentic_app.py`, or pytest. Both paths
can be overridden with env vars, which the test suite uses to point at temp DBs.
"""
import os
from pathlib import Path

from sqlalchemy import create_engine, Engine

SOLUTION_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CULTPASS_DB_PATH = SOLUTION_ROOT / "data" / "external" / "cultpass.db"
DEFAULT_UDAHUB_DB_PATH = SOLUTION_ROOT / "data" / "core" / "udahub.db"


def cultpass_db_path() -> str:
    return os.environ.get("CULTPASS_DB_PATH", str(DEFAULT_CULTPASS_DB_PATH))


def udahub_db_path() -> str:
    return os.environ.get("UDAHUB_DB_PATH", str(DEFAULT_UDAHUB_DB_PATH))


def get_cultpass_engine(db_path: str | None = None) -> Engine:
    return create_engine(f"sqlite:///{db_path or cultpass_db_path()}")


def get_udahub_engine(db_path: str | None = None) -> Engine:
    return create_engine(f"sqlite:///{db_path or udahub_db_path()}")
