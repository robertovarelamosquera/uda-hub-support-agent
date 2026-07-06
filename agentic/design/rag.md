# Knowledge Retrieval (RAG) Design

## Source data

All KB articles live in the `Knowledge` table of `udahub.db` (`account_id="cultpass"`), loaded
from `data/external/cultpass_articles.jsonl` by `02_core_db_setup.ipynb`. There are 14 short
articles (no chunking needed — each article is a single self-contained answer, a few hundred
words at most), spanning login/access, billing, subscriptions, reservations, account management,
technical troubleshooting, and privacy.

## Embedding & indexing (`agentic/tools/knowledge_tools.py`)

- **Model**: `text-embedding-3-small` (OpenAI), via `langchain_openai.OpenAIEmbeddings`.
- **What gets embedded**: `title + "\n" + content` for each article.
- **Caching**: embeddings are computed once and cached to `data/core/kb_embeddings.json`, keyed by
  `article_id` plus a hash of the article content. On startup, `build_index()` reloads the cache,
  re-embeds only articles whose content hash changed (new/edited articles), and writes the cache
  back. This keeps the cost and latency of every run negligible (14 articles ≈ a fraction of a
  cent, embedded once).
- **Similarity**: cosine similarity between the query embedding and each cached article embedding,
  computed with plain `numpy` (no vector DB needed at this scale).

## Retrieval call (`retrieve_knowledge(query, top_k=3)`)

Returns the `top_k` articles ranked by cosine similarity, each with `{article_id, title, content,
score}`. This is called as a deterministic function from inside `resolver_agent`, not exposed as an
LLM-invoked tool — retrieval should not depend on the model's discretion to call it correctly, and
this makes retrieval independently unit-testable.

## Answer generation & confidence

`resolver_agent`:
1. Calls `retrieve_knowledge(ticket_text)`.
2. If the top article's similarity is below `MIN_SIMILARITY = 0.35`, treats this as "no relevant
   knowledge found" and routes straight to escalation without calling the LLM for an answer.
3. Otherwise, prompts the LLM with only the retrieved articles' content (never open-ended
   knowledge) and asks for a structured `{answer, confidence}` — `confidence` (0-1) is the model's
   own assessment of how directly the retrieved articles address the specific question asked.
4. Final confidence = `0.5 * top_similarity + 0.5 * llm_confidence`.
5. If final confidence `< CONFIDENCE_THRESHOLD = 0.6`, `resolver_agent` routes to
   `escalation_agent` instead of returning the drafted answer — this is the "escalates when no
   relevant knowledge base article is found" behavior the rubric asks for, generalized to "escalates
   when the match is weak," not just when there are zero results.

## Why not a vector database

At 14 articles, an in-memory numpy array is faster to set up, has zero infra, and is trivially
testable — a vector DB (Chroma/FAISS/pgvector) would be the natural upgrade if the KB grows into
the hundreds/thousands of articles, since cosine similarity over a flat array is O(n) per query.
