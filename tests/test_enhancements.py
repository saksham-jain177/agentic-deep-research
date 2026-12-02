"""Tests for mock-stream JSON responses, no-progress breaker, and quote entailment."""

import logging
from unittest.mock import MagicMock, patch

import draft_agent
import research_agent
import stream_cli
from eval.citations import parse_report
from eval.judge import HeuristicJudge, quote_entails_claim
from eval.verify import verify_pairs


def test_mock_stream_emits_valid_json_without_parse_warnings(caplog):
    """_mock_stream must satisfy JSON callers with zero JSONDecodeError warnings."""
    with caplog.at_level(logging.WARNING):
        report = draft_agent.collect_streamed_report(
            stream_cli._mock_stream(deep=False, words=200)
        )

    json_warnings = [
        r.getMessage() for r in caplog.records if "JSONDecodeError" in r.getMessage()
    ]
    assert json_warnings == []
    assert len(report["sections"]) >= 1
    verdict = report["sections"][0]["verification"]
    assert verdict["verdict"] == "supported"
    assert verdict["notes"] == "Mock verification passed."


def test_merge_unique_sources_deduplicates_and_respects_limit():
    data = [{"url": "https://a.com", "title": "A", "content": "x"}]
    url_set = {"https://a.com"}
    candidates = [
        {"url": "https://a.com", "title": "A dup", "content": "x"},
        {"url": "https://b.com", "title": "B", "content": "y"},
        {"url": "https://c.com", "title": "C", "content": "z"},
    ]
    added = research_agent._merge_unique_sources(data, url_set, candidates, limit=2)
    assert added == 1
    assert [d["url"] for d in data] == ["https://a.com", "https://b.com"]


def test_deep_research_no_progress_breaker_stops_on_zero_new_urls(monkeypatch, caplog):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    monkeypatch.setattr(research_agent, "VECTOR_STORE_ENABLED", False)

    fake_client = MagicMock()
    fake_client.search.side_effect = [
        {"results": [{"title": "S1", "url": "https://s1.example/a", "content": "alpha"}]},
        {"results": [{"title": "S1 dup", "url": "https://s1.example/a", "content": "alpha"}]},
        {"results": [{"title": "S2", "url": "https://s2.example/b", "content": "beta"}]},
    ]

    with patch.object(research_agent, "TavilyClient", return_value=fake_client):
        with caplog.at_level(logging.INFO):
            results = research_agent.research_web("test query", deep_research=True)

    assert len(results) == 1
    assert any("No-progress breaker" in r.getMessage() for r in caplog.records)


def test_quote_entails_claim_checks_grounding_numbers_and_tokens():
    source = (
        "Global wheat yields drop 6% per degree of warming according to field trials. "
        "Unrelated sentence about rice cultivation in deltas."
    )
    assert quote_entails_claim(
        "Wheat yields drop 6% per degree of warming.",
        "Global wheat yields drop 6% per degree of warming according to field trials.",
        source,
    ) is True
    # Fabricated quote not present in source
    assert quote_entails_claim(
        "Wheat yields drop 6% per degree of warming.",
        "Wheat yields drop 6% per degree of warming in every country.",
        source,
    ) is False
    # Number mismatch
    assert quote_entails_claim(
        "Wheat yields drop 12% per degree of warming.",
        "Global wheat yields drop 6% per degree of warming according to field trials.",
        source,
    ) is False
    # Unrelated quote from source
    assert quote_entails_claim(
        "Wheat yields drop 6% per degree of warming.",
        "Unrelated sentence about rice cultivation in deltas.",
        source,
    ) is False


def test_verify_pairs_populates_quote_verified():
    report = (
        "## Findings\n"
        "Wheat yields drop 6% per degree of warming [1].\n\n"
        "## References\n"
        "[1] Climate report - https://example.com/climate\n"
    )
    sources = [
        {
            "url": "https://example.com/climate",
            "title": "Climate report",
            "content": "Global wheat yields drop 6% per degree of warming in trials.",
        }
    ]
    parsed = parse_report(report)
    verdicts = verify_pairs(parsed, sources, HeuristicJudge())
    assert len(verdicts) == 1
    assert verdicts[0].supported is True
    assert verdicts[0].quote_verified is True


def test_cache_filter_rejects_generic_phrase_match_without_topic_overlap():
    quantum_doc = {
        "content": "Advancements in Quantum Algorithms and superconducting qubits.",
        "metadata": {
            "type": "source",
            "title": "Unveiling the Future: Exploring the Latest Quantum Computing Breakthroughs - Blacan",
            "url": "https://example.test/quantum",
        },
        "distance": 0.7,
        "rerank_score": 2.82,
    }
    superintel_doc = {
        "content": "Safe superintelligence architectures and alignment benchmarks.",
        "metadata": {
            "type": "source",
            "title": "Recent Superintelligence Research",
            "url": "https://example.test/superintelligence",
        },
        "distance": 0.6,
        "rerank_score": 3.1,
    }

    accepted = research_agent._filter_relevant_cache_results(
        [quantum_doc, superintel_doc],
        query="Latest advancements in Superintelligence",
    )
    assert accepted == [superintel_doc]


def test_clean_source_text_flattens_links_html_headings_and_dollars():
    import app

    raw = "## Heading\nRead [this **link**](https://example.com) for <b>$100</b>.\n### Subhead\nNext line."
    cleaned = app._clean_source_text(raw)
    assert "https://example.com" not in cleaned
    assert "<b>" not in cleaned
    assert "##" not in cleaned
    assert r"\$100" in cleaned
    assert "this **link**" in cleaned
