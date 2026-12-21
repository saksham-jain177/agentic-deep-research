"""Keyless offline demo: ``WEBAPP_MOCK_MODE`` must make the Streamlit app usable.

The app is driven through ``streamlit.testing.v1.AppTest`` - the real script is
executed, not a stubbed copy - with every API key removed. Mock mode must need
no keys, make no provider request, and stream a contract-valid fixed sample
report through the same progress/export path as a live run.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = PROJECT_ROOT / "app.py"

KEY_VARS = (
    "TAVILY_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "WEBAPP_MOCK_MODE",
)


def _clear_keys(monkeypatch):
    for name in KEY_VARS:
        monkeypatch.delenv(name, raising=False)


def _extract_app_function(name: str, namespace: dict):
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    picked = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    assert picked, f"{name} not found in app.py"
    exec(compile(ast.Module(body=picked, type_ignores=[]), "app.py", "exec"), namespace)
    return namespace[name]


def test_missing_api_keys_is_mock_aware(monkeypatch):
    import os

    _clear_keys(monkeypatch)
    missing = _extract_app_function("_missing_api_keys", {"os": os})

    live = missing()
    assert "TAVILY_API_KEY" in live
    assert any("OPENROUTER_API_KEY" in item for item in live)

    # Offline demo makes no provider calls, so it needs no keys.
    assert missing(mock=True) == []

    monkeypatch.setenv("TAVILY_API_KEY", "tvly-" + "x" * 30)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    assert missing() == []


def test_mock_events_are_offline_and_contract_valid(monkeypatch):
    import report_contract
    import webapp_mock

    _clear_keys(monkeypatch)
    events = list(
        webapp_mock.stream_mock_web_events(
            "any query",
            deep_research=False,
            target_word_count=1000,
            writing_style="academic",
            citation_format="APA",
            language="english",
        )
    )
    assert [next(iter(event)) for event in events] == ["research", "draft"]
    sources = events[0]["research"]["research"]
    assert len(sources) == 2
    assert events[1]["draft"]["research"] == sources
    report = json.loads(events[1]["draft"]["draft"])
    report_contract.assert_valid(report)
    assert report["metadata"]["model"] == "offline mock"
    assert report["metadata"]["citation_format"] == "APA"


def _app_test(monkeypatch, *, mock_mode: bool):
    import dotenv
    from streamlit.testing.v1 import AppTest

    _clear_keys(monkeypatch)
    # Never let a developer's local .env leak keys into a keyless-app test.
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: False)
    if mock_mode:
        monkeypatch.setenv("WEBAPP_MOCK_MODE", "true")
    at = AppTest.from_file(str(APP_PATH), default_timeout=300)
    at.run()
    return at


def _button(at, label):
    matches = [b for b in at.button if b.label == label]
    assert matches, f"button {label!r} not rendered"
    return matches[0]


class TestWebAppMockMode:
    def test_app_starts_and_streams_mock_run_without_keys(self, monkeypatch):
        at = _app_test(monkeypatch, mock_mode=True)
        assert not at.exception, [str(e.value) for e in at.exception]

        # No key gate in the way: the demo is runnable and asks for no keys.
        run_button = _button(at, "Run Research")
        assert not run_button.disabled
        assert not any("Missing:" in w.value for w in at.warning)
        assert not any("TAVILY_API_KEY" == t.label for t in at.text_input)
        assert any("OFFLINE DEMO MODE" in w.value for w in at.warning)

        _button(at, "Run Research").click().run()
        assert not at.exception, [str(e.value) for e in at.exception]
        assert not at.error, [str(e.value) for e in at.error]
        assert any("Research completed" in s.value for s in at.success)

        sources = at.session_state["research_data"]
        assert len(sources) == 2
        report = json.loads(at.session_state["response"])
        assert report["metadata"]["model"] == "offline mock"
        assert report["sections"]
        assert at.session_state["pdf_buffer"] is not None
        assert at.session_state["word_buffer"] is not None
        assert any("Offline demo output" in c.value for c in at.caption)

    def test_live_mode_without_keys_stays_gated(self, monkeypatch):
        at = _app_test(monkeypatch, mock_mode=False)
        assert not at.exception, [str(e.value) for e in at.exception]
        assert _button(at, "Run Research").disabled
        assert any("Missing:" in w.value for w in at.warning)
        assert any("Add your API keys" in i.value for i in at.info)
