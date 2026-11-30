from types import SimpleNamespace
import sys

import research_agent


SUGAR_RESULT = {
    "content": "Sugar slows metabolism and increases insulin resistance.",
    "metadata": {
        "type": "source",
        "query": "impact of sugar on metabolic health",
        "title": "Does Sugar Slow Metabolism?",
        "url": "https://example.test/sugar",
    },
    "distance": 2.2,
    "rerank_score": -11.0,
}


def test_irrelevant_cache_is_rejected_and_summaries_are_never_sources():
    summary = {
        **SUGAR_RESULT,
        "metadata": {**SUGAR_RESULT["metadata"], "type": "summary"},
        "rerank_score": 9.0,
    }
    relevant = {
        **SUGAR_RESULT,
        "metadata": {**SUGAR_RESULT["metadata"], "title": "Relevant result"},
        "distance": 0.5,
        "rerank_score": 6.5,
    }

    accepted = research_agent._filter_relevant_cache_results(
        [SUGAR_RESULT, summary, relevant]
    )

    assert accepted == [relevant]


def test_distance_gate_is_used_when_reranker_score_is_unavailable():
    close = {**SUGAR_RESULT, "distance": 0.5, "rerank_score": None}
    far = {**SUGAR_RESULT, "distance": 2.2, "rerank_score": None}
    missing = {**SUGAR_RESULT, "distance": None, "rerank_score": None}

    assert research_agent._filter_relevant_cache_results([close, far, missing]) == [close]


def test_bad_cache_never_short_circuits_fresh_search(monkeypatch):
    calls = {}

    class FakeVectorStore:
        def search(self, **kwargs):
            calls["vector_search"] = kwargs
            return [dict(SUGAR_RESULT) for _ in range(5)]

        def add_research_data(self, **kwargs):
            return 0

    class FakeTavilyClient:
        def __init__(self, api_key):
            calls["api_key"] = api_key

        def search(self, query, **kwargs):
            calls["tavily_query"] = query
            return {"results": [{
                "title": "Inter-agent communication protocol overview",
                "content": "This source explains how agents exchange messages and coordinate work.",
                "url": "https://example.test/agents",
            }]}

    monkeypatch.setenv("PREFER_CACHE_RESULTS", "true")
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    monkeypatch.setattr(research_agent, "VECTOR_STORE_ENABLED", True)
    monkeypatch.setattr(research_agent, "vector_store", FakeVectorStore())
    monkeypatch.setattr(research_agent, "TavilyClient", FakeTavilyClient)
    monkeypatch.setitem(
        sys.modules,
        "vector_store",
        SimpleNamespace(rerank_documents=lambda query, docs, top_k=10: list(docs)[:top_k]),
    )

    result = research_agent.research_web("Inter agent communication")

    assert calls["vector_search"]["source_only"] is True
    assert calls["vector_search"]["top_k"] == 5
    assert calls["tavily_query"] == "Inter agent communication"
    assert len(result) == 1
    assert result[0]["title"] == "Inter-agent communication protocol overview"
    assert "sugar" not in result[0]["content"].lower()


def test_no_relevant_cache_and_no_tavily_key_returns_error_not_bad_sources(monkeypatch):
    class FakeVectorStore:
        def search(self, **kwargs):
            return [dict(SUGAR_RESULT) for _ in range(5)]

    monkeypatch.setenv("PREFER_CACHE_RESULTS", "true")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr(research_agent, "VECTOR_STORE_ENABLED", True)
    monkeypatch.setattr(research_agent, "vector_store", FakeVectorStore())

    result = research_agent.research_web("Inter agent communication")

    assert result[0]["error"] == "Missing TAVILY_API_KEY"
    assert not any("sugar" in item.get("content", "").lower() for item in result)
