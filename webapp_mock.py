"""Deterministic zero-provider report data for Streamlit's explicit demo mode."""

from __future__ import annotations

import json


def build_mock_web_report(
    query: str,
    *,
    deep_research: bool,
    target_word_count: int,
    writing_style: str,
    citation_format: str,
    language: str,
) -> tuple[list[dict], str]:
    """Return sample sources and a contract-valid report without provider calls.

    The report body is intentionally a fixed climate/agriculture sample, not a
    response to ``query``. The UI must label it as demo content. The existing
    CLI mock stream stubs each LLM entry point and clears real credentials for
    the duration, keeping this path offline even when a developer has a .env.
    """
    del query  # the fixed sample is deliberately not query-specific
    import stream_cli
    from draft_agent import collect_streamed_report
    from report_contract import assert_valid

    sources = [
        {
            "title": "Climate report",
            "url": "https://example.com/climate",
            "content": "Global wheat yields fall by 6% per degree of warming.",
        },
        {
            "title": "Agri study",
            "url": "https://example.org/agri",
            "content": "Farmers adapt via drought-resistant cultivars.",
        },
    ]
    report = collect_streamed_report(
        stream_cli._mock_stream(deep_research, target_word_count)
    )
    report["metadata"].update(
        model="offline mock",
        language=language.lower(),
        writing_style=writing_style.lower(),
        citation_format=citation_format,
    )
    assert_valid(report)
    return sources, json.dumps(report, ensure_ascii=False)


def stream_mock_web_events(
    query: str,
    *,
    deep_research: bool,
    target_word_count: int,
    writing_style: str,
    citation_format: str,
    language: str,
):
    """Yield the same per-node events as ``graph_app.stream`` for the demo.

    ``app.py`` drives its progress loop and export generation from these two
    events, so mock mode reuses the live code path instead of a second UI
    branch. The draft event repeats ``research`` because the UI reads the
    sources from whichever event carries the draft.
    """
    sources, report_json = build_mock_web_report(
        query,
        deep_research=deep_research,
        target_word_count=target_word_count,
        writing_style=writing_style,
        citation_format=citation_format,
        language=language,
    )
    yield {"research": {"research": sources}}
    yield {"draft": {"research": sources, "draft": report_json}}
