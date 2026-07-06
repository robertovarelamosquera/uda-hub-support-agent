"""UDA-Hub CLI entrypoint.

Run with:  python 03_agentic_app.py [ticket_id] [external_user_id]

`ticket_id` doubles as the session/thread id (short-term memory scope).
`external_user_id` must match a seeded CultPass user id from
data/external/cultpass_users.jsonl (e.g. "a4ab87" for Alice Kingsley, who has
an is_blocked=True account and a cancelled/basic subscription -- good for
exercising escalation/ops paths; "f556c0" for Bob Stone, an active basic
subscriber, is a good default for a happy-path resolution).

Requires OPENAI_API_KEY in a .env file at the project root (see .env.example).
"""
import sys

from dotenv import load_dotenv

from utils import chat_interface

load_dotenv()

# IDEALLY YOUR ONLY IMPORT HERE IS:
from agentic.workflow import orchestrator


def main() -> None:
    ticket_id = sys.argv[1] if len(sys.argv) > 1 else "demo-ticket-1"
    external_user_id = sys.argv[2] if len(sys.argv) > 2 else "f556c0"
    chat_interface(orchestrator, ticket_id, external_user_id)


if __name__ == "__main__":
    main()
