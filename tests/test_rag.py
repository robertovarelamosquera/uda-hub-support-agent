"""Tests for KB retrieval: a mocked-embeddings unit test (no network) plus one
real-embeddings integration test (skipped without OPENAI_API_KEY) that shows
semantic matching beyond literal keyword overlap.
"""
from agentic.tools.knowledge_tools import KnowledgeIndex
from tests.conftest import requires_openai_key


class FakeEmbeddings:
    """Deterministic bag-of-keywords 'embedding' so ranking is exactly checkable
    without any network calls."""

    KEYWORDS = ["login", "billing", "reservation"]

    def embed_query(self, text: str) -> list[float]:
        text_l = text.lower()
        return [1.0 if kw in text_l else 0.0 for kw in self.KEYWORDS]


def test_retrieve_knowledge_ranks_relevant_article_first(udahub_db, tmp_path):
    index = KnowledgeIndex(
        embeddings=FakeEmbeddings(), cache_path=tmp_path / "kb_cache_login.json"
    ).build()

    results = index.query("I can't login to my account, forgot my password", top_k=1)
    assert results[0]["title"] == "Login Issues"
    assert results[0]["score"] > 0


def test_retrieve_knowledge_zero_score_for_unrelated_query(udahub_db, tmp_path):
    index = KnowledgeIndex(
        embeddings=FakeEmbeddings(), cache_path=tmp_path / "kb_cache_unrelated.json"
    ).build()

    results = index.query("what time does the museum open on weekends", top_k=1)
    assert results[0]["score"] == 0.0


def test_embedding_cache_avoids_recompute(udahub_db, tmp_path):
    cache_path = tmp_path / "kb_cache_reuse.json"
    calls = {"count": 0}

    class CountingEmbeddings(FakeEmbeddings):
        def embed_query(self, text: str) -> list[float]:
            calls["count"] += 1
            return super().embed_query(text)

    KnowledgeIndex(embeddings=CountingEmbeddings(), cache_path=cache_path).build()
    first_call_count = calls["count"]
    assert first_call_count == 2  # two seeded articles

    # rebuilding against the same (unchanged) content should hit the cache, not re-embed
    KnowledgeIndex(embeddings=CountingEmbeddings(), cache_path=cache_path).build()
    assert calls["count"] == first_call_count


@requires_openai_key
def test_retrieve_knowledge_semantic_match_with_real_embeddings(udahub_db, tmp_path):
    index = KnowledgeIndex(cache_path=tmp_path / "kb_cache_real.json").build()

    # "sign into" never appears in the article; only real semantic embeddings connect it.
    results = index.query("I can't sign into my account", top_k=1)
    assert results[0]["title"] == "Login Issues"
