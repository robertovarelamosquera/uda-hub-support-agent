"""RAG retrieval over the `Knowledge` table in udahub.db.

See agentic/design/rag.md for the full design writeup. In short: embed each
article once with OpenAI's text-embedding-3-small, cache the vectors on disk
keyed by a content hash (so edits re-embed but unchanged articles don't), and
rank by cosine similarity with plain numpy — no vector DB needed at this scale.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional, TypedDict

import numpy as np
from langchain_openai import OpenAIEmbeddings
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from agentic.db import SOLUTION_ROOT, get_udahub_engine
from agentic.llm_config import openai_client_kwargs
from data.models import udahub

EMBED_MODEL = "text-embedding-3-small"
CACHE_PATH = SOLUTION_ROOT / "data" / "core" / "kb_embeddings.json"
MIN_SIMILARITY = 0.35


class RetrievedArticle(TypedDict):
    article_id: str
    title: str
    content: str
    score: float


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_cache(cache_path: Path) -> dict:
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    return {}


def _save_cache(cache_path: Path, cache: dict) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache), encoding="utf-8")


def _fetch_articles(account_id: str, engine: Engine | None) -> list[udahub.Knowledge]:
    session = sessionmaker(bind=engine or get_udahub_engine())()
    try:
        return session.query(udahub.Knowledge).filter_by(account_id=account_id).all()
    finally:
        session.close()


class KnowledgeIndex:
    """In-memory cosine-similarity index over cached embeddings of KB articles."""

    def __init__(
        self,
        embeddings: Optional[OpenAIEmbeddings] = None,
        account_id: str = "cultpass",
        engine: Engine | None = None,
        cache_path: Path | None = None,
    ):
        self.embeddings = embeddings or OpenAIEmbeddings(
            model=EMBED_MODEL, **openai_client_kwargs()
        )
        self.account_id = account_id
        self.engine = engine
        self.cache_path = cache_path or CACHE_PATH
        self._articles: list[udahub.Knowledge] = []
        self._vectors: np.ndarray = np.zeros((0, 0))

    def build(self) -> "KnowledgeIndex":
        articles = _fetch_articles(self.account_id, self.engine)
        cache = _load_cache(self.cache_path)
        changed = False
        vectors = []
        for article in articles:
            text = f"{article.title}\n{article.content}"
            content_hash = _content_hash(text)
            cached = cache.get(article.article_id)
            if cached and cached.get("hash") == content_hash:
                vector = cached["vector"]
            else:
                vector = self.embeddings.embed_query(text)
                cache[article.article_id] = {"hash": content_hash, "vector": vector}
                changed = True
            vectors.append(vector)

        if changed:
            _save_cache(self.cache_path, cache)

        self._articles = articles
        self._vectors = np.array(vectors, dtype=float) if vectors else np.zeros((0, 0))
        return self

    def query(self, text: str, top_k: int = 3) -> list[RetrievedArticle]:
        if not self._articles:
            return []
        query_vector = np.array(self.embeddings.embed_query(text), dtype=float)
        denom = np.linalg.norm(self._vectors, axis=1) * np.linalg.norm(query_vector)
        denom[denom == 0] = 1e-8
        scores = (self._vectors @ query_vector) / denom
        ranked_idx = np.argsort(-scores)[:top_k]
        return [
            {
                "article_id": self._articles[i].article_id,
                "title": self._articles[i].title,
                "content": self._articles[i].content,
                "score": float(scores[i]),
            }
            for i in ranked_idx
        ]


_default_index: Optional[KnowledgeIndex] = None


def get_default_index() -> KnowledgeIndex:
    global _default_index
    if _default_index is None:
        _default_index = KnowledgeIndex().build()
    return _default_index


def retrieve_knowledge(
    query: str, top_k: int = 3, index: Optional[KnowledgeIndex] = None
) -> list[RetrievedArticle]:
    """Retrieve the top_k most relevant KB articles for a query, ranked by cosine
    similarity. Called as a deterministic function from resolver_agent (not
    exposed as an LLM tool), so retrieval is independently testable."""
    idx = index or get_default_index()
    return idx.query(query, top_k=top_k)
