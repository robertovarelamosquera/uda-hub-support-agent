# UDA-Hub — Multi-Agent Support System for CultPass

UDA-Hub is a LangGraph multi-agent system that reads incoming CultPass support tickets,
classifies them, resolves them via RAG over a knowledge base or via database-backed tools, and
escalates to a human when it can't confidently resolve the issue — while persisting both
per-session and cross-session customer memory.

See [`agentic/design/architecture.md`](agentic/design/architecture.md) for the full multi-agent
design (with a Mermaid diagram) and [`agentic/design/rag.md`](agentic/design/rag.md) for how
knowledge retrieval works.

## Getting Started

### Dependencies

- Python 3.14 (developed/tested against 3.14.6; earlier 3.11+ should also work, untested)
- An OpenAI API key (`gpt-4o-mini` for chat/classification, `text-embedding-3-small` for RAG) —
  **or** a Udacity/Vocareum-provisioned key (starts with `voc-`), which is automatically routed
  through Vocareum's OpenAI-compatible proxy instead (see `agentic/llm_config.py`). Both were
  verified working end-to-end (chat + embeddings) against the Vocareum proxy during development.
- See `requirements.txt` for direct dependencies, or `requirements.lock.txt` for the exact
  versions installed during development (`pip freeze` output).

### Installation

```bash
cd solution
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# then edit .env and set EITHER:
#   OPENAI_API_KEY=sk-...        (a direct OpenAI key), OR
#   VOCAREUM_API_KEY=voc-...     (a Udacity classroom-issued key)
```

### Set up the databases

The two setup notebooks create `data/external/cultpass.db` (the CultPass account's own data —
users, subscriptions, experiences, reservations) and `data/core/udahub.db` (UDA-Hub's own data —
accounts, tickets, ticket messages/metadata, the knowledge base, and long-term customer memory).
Both `.db` files are gitignored — regenerate them by running the notebooks:

```bash
jupyter execute --inplace 01_external_db_setup.ipynb
jupyter execute --inplace 02_core_db_setup.ipynb
```

(or open them in Jupyter/VS Code and "Run All"). The knowledge base is seeded from
`data/external/cultpass_articles.jsonl`, which has 14 articles spanning login/access, billing,
subscriptions, reservations, account management, technical troubleshooting, and privacy.

### Run the chat app

```bash
python 03_agentic_app.py [ticket_id] [external_user_id]
```

- `ticket_id` doubles as the LangGraph `thread_id` (session/short-term memory scope) — reusing it
  across runs resumes the same conversation; a new one starts a fresh ticket.
- `external_user_id` must be a seeded CultPass user id from `data/external/cultpass_users.jsonl`.
  Defaults to `f556c0` (Bob Stone, active basic subscriber — good for a straightforward
  resolution). Try `a4ab87` (Alice Kingsley, blocked account, cancelled subscription) to see
  ops/escalation paths.

Example:

```bash
python 03_agentic_app.py demo-1 f556c0
User: Hi, I can't log in to my account
Assistant: ...
User: quit
```

The first call to the resolver builds and caches KB article embeddings to
`data/core/kb_embeddings.json` (also gitignored) — subsequent runs reuse the cache unless an
article's content changes.

## Testing

```bash
pytest                        # everything (skips LLM-dependent tests if OPENAI_API_KEY is unset)
pytest -m "not integration"   # unit tests only, no network calls, always fast
pytest -m integration         # end-to-end + real-embedding tests, requires OPENAI_API_KEY
```

### Break down of tests

- `tests/test_tools.py` — the 3 CultPass tools (`lookup_account`, `manage_subscription`,
  `cancel_reservation`) against a seeded temp SQLite DB: happy paths, unknown accounts, and
  invalid state transitions (e.g. cancelling an already-cancelled subscription).
- `tests/test_memory.py` — ticket/user bootstrap idempotency, ticket history retrieval
  (excluding the current ticket), and long-term memory read/write.
- `tests/test_rag.py` — retrieval ranking and embedding-cache reuse with a deterministic fake
  embedder (no network), plus one real-embeddings test showing semantic matching beyond literal
  keyword overlap ("sign into" → "Login Issues").
- `tests/test_workflow.py` — full graph runs: resolves via KB, escalates on an unanswerable
  question, routes to the ops agent and actually cancels a subscription in the DB, and confirms
  long-term memory persists into a second, brand-new ticket for the same customer.

All DB-backed tests use temp SQLite files (via `tmp_path` + env-var overrides in
`agentic/db.py`) — they never touch the real `data/*.db` files.

## Project Instructions

This section documents the student deliverables for this project (per the assignment rubric):

- **Data setup**: `01_external_db_setup.ipynb` / `02_core_db_setup.ipynb` initialize both
  databases; the knowledge base was expanded from 4 to 14 articles across diverse categories.
- **Multi-agent architecture**: documented in `agentic/design/architecture.md`, implemented as a
  hand-built LangGraph `StateGraph` (not the `langgraph_supervisor` prebuilt helper) with 4
  specialized agents — classifier, resolver (RAG), ops (tools), escalation — plus load/finalize
  memory nodes. See `agentic/workflow.py`.
- **Routing**: `agentic/agents/classifier_agent.py` classifies every ticket into
  `{issue_type, urgency, route}` and the graph conditionally dispatches accordingly.
- **Knowledge retrieval + tools**: `agentic/tools/knowledge_tools.py` (RAG, see `rag.md`) and
  `agentic/tools/cultpass_tools.py` (3 DB-backed tools).
- **Memory**: short-term via LangGraph's `SqliteSaver` checkpointer (`data/core/checkpoints.db`,
  keyed by `thread_id`); long-term via the new `CustomerMemory` table in
  `data/models/udahub.py`, read/written by `agentic/agents/memory_agent.py`.
- **Logging**: every node logs a structured JSON line to `logs/agent_runs.jsonl` via
  `agentic/logging_utils.py`.
- **Tests**: `tests/` (see above).

## Built With

- [LangGraph](https://github.com/langchain-ai/langgraph) — agent orchestration graph
- [LangChain](https://github.com/langchain-ai/langchain) / [langchain-openai](https://github.com/langchain-ai/langchain) — LLM/tool/embeddings integration
- [OpenAI API](https://platform.openai.com/) — `gpt-4o-mini` (chat) + `text-embedding-3-small` (RAG)
- [SQLAlchemy](https://www.sqlalchemy.org/) — database models/ORM (SQLite)
- [pytest](https://pytest.org/) — test suite

## License
[License](../LICENSE.md)
