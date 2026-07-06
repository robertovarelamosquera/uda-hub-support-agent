# UDA-Hub Multi-Agent Architecture

## Pattern

UDA-Hub uses a **supervisor-style routing graph** built with LangGraph's `StateGraph`. A single
shared `AgentState` flows through a fixed sequence of nodes; a classifier node inspects the
ticket and picks one of three specialized downstream agents. This is not the `langgraph_supervisor`
prebuilt helper — the graph is hand-built (nodes + conditional edges) so the routing logic is
explicit and inspectable.

```mermaid
flowchart TD
    START([START]) --> LC[load_context]
    LC --> CL[classifier_agent]
    CL -- route=ops --> OPS[ops_agent]
    CL -- route=knowledge --> RES[resolver_agent]
    CL -- route=escalate --> ESC[escalation_agent]
    RES -- confidence >= 0.6 --> FIN[finalize]
    RES -- confidence < 0.6 --> ESC
    OPS --> FIN
    ESC --> FIN
    FIN --> END([END])
```

## Agents and responsibilities

| Node | File | Responsibility |
|---|---|---|
| `load_context` | `agents/memory_agent.py` | Resolves `account_id`/`external_user_id` from the first turn, creates/loads the `Ticket` row in `udahub.db`, pulls prior ticket history + long-term `CustomerMemory` rows for this user, injects a `SystemMessage` with that context. |
| `classifier_agent` | `agents/classifier_agent.py` | LLM node (structured output) that reads the ticket and produces `{issue_type, urgency, route}`. `route` is one of `ops` (account/subscription/reservation action requested), `knowledge` (informational question), `escalate` (explicit request for a human, or abusive/out-of-scope content). This is where task routing/role assignment happens. |
| `resolver_agent` | `agents/resolver_agent.py` | RAG node: embeds the ticket text, retrieves top-k KB articles from a cached embedding index, asks the LLM to answer **only** from retrieved content, and returns a structured `{answer, confidence}`. Confidence blends embedding similarity with the LLM's self-rating. |
| `ops_agent` | `agents/ops_agent.py` | A `create_agent` (LangChain's ReAct-style agent constructor) sub-agent scoped to the 3 CultPass tools (account lookup, subscription management, reservation cancellation). Runs its own bounded tool-call loop and returns a final assistant message. |
| `escalation_agent` | `agents/escalation_agent.py` | Summarizes the issue for a human agent, marks the ticket `escalated`, and returns a user-facing "we've escalated this" message. |
| `finalize` | `agents/memory_agent.py` | Persists the assistant reply to `TicketMessage`, updates `TicketMetadata.status`, and writes a `CustomerMemory` row (resolved-issue summary / detected preference) for future tickets from this user. |

## State schema (`agents/state.py`)

```python
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    ticket_id: str            # thread_id / session key
    account_id: str           # "cultpass" for this integration
    external_user_id: str     # CultPass user id (from the calling channel)
    user_id: str | None       # udahub internal user id, resolved in load_context
    issue_type: str | None
    urgency: str | None
    route: str | None         # "ops" | "knowledge" | "escalate"
    retrieved_articles: list[dict]
    confidence: float | None
    escalated: bool
    resolution_summary: str | None
```

`messages` is the only field LangGraph merges automatically (via `add_messages`); every other
field is overwritten by whichever node sets it, which is why every node returns a partial-state
dict rather than mutating in place.

## Input handling

Incoming tickets arrive as `{"messages": [...], "external_user_id": ..., "account_id": ...}` on
the **first** turn of a session (see `utils.chat_interface`). `account_id`/`external_user_id` only
need to be supplied once — `load_context` persists them into the checkpointed state, so subsequent
turns on the same `thread_id` only need a new `HumanMessage`. Ticket metadata such as channel is
read from the `Ticket`/`TicketMetadata` rows once the ticket exists.

## Decision-making flow

1. `load_context` always runs first and is idempotent — safe to run on every turn of a session.
2. `classifier_agent` re-classifies on every turn (a conversation can shift from an informational
   question to an action request mid-thread).
3. Routing is a plain conditional edge (`add_conditional_edges`) keyed off `state["route"]`.
4. `resolver_agent` is the only node with a second decision point (confidence threshold) — this is
   where the "escalate when no relevant knowledge is found" rubric requirement is implemented.
5. All three terminal branches (`ops_agent`, `escalation_agent`, high-confidence `resolver_agent`)
   converge on `finalize`, so persistence/memory-writing logic lives in exactly one place.

## Memory

- **Short-term / session** — LangGraph `SqliteSaver` checkpointer (`data/core/checkpoints.db`),
  keyed by `thread_id = ticket_id`. Gives durable, inspectable state across turns and process
  restarts (`orchestrator.get_state_history(config)`).
- **Long-term / cross-session** — a dedicated `CustomerMemory` table in `udahub.py`
  (`user_id, memory_type, content, created_at`). Written by `finalize` after every resolved or
  escalated ticket; read by `load_context` at the start of any new ticket for a returning user, so
  the assistant can reference prior resolutions and stated preferences.

## Error handling & edge cases

- Tools return `{"error": "..."}` structured dicts instead of raising, so the `ops_agent`'s LLM can
  react to a failed lookup/action (e.g. "no account found for that id") instead of crashing the graph.
- `resolver_agent` escalates automatically when the top retrieved article's similarity is below a
  floor (no relevant knowledge exists) even before asking the LLM to answer.
- `classifier_agent` routes straight to `escalate` for explicit human requests, so those never pass
  through the (slower, costlier) resolver/ops path.
- All node entry/exit, routing decisions, and tool calls are logged as structured JSON lines via
  `agentic/logging_utils.py` (`logs/agent_runs.jsonl`) for post-hoc auditing.
