"""Structured JSONL logging of agent/node decisions, for the "searchable logs" rubric item.

Each call appends one JSON line to logs/agent_runs.jsonl (created on first use) and
also emits to the console logger, so `grep`/`jq` over the log file is enough to
audit what a given ticket_id did without re-running anything.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentic.db import SOLUTION_ROOT

LOG_PATH = SOLUTION_ROOT / "logs" / "agent_runs.jsonl"

logger = logging.getLogger("uda_hub")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)


def log_event(ticket_id: str, node: str, **fields: Any) -> None:
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ticket_id": ticket_id,
        "node": node,
        **fields,
    }
    logger.info(json.dumps(event, default=str))

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, default=str) + "\n")
