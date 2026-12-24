"""Tests for replay coverage and fixture provenance.

Coverage answers "how much of the gold set was actually scored, and where did
those fixtures come from?" - the question a headline score cannot answer about
itself. These run offline like the rest of the eval tests.
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.__main__ import main as cli_main  # noqa: E402
from eval.coverage import TierCoverage, compute_coverage, recording_ids, render_coverage  # noqa: E402
from eval.goldset import load_goldset, parse_goldset  # noqa: E402
from eval.judge import HeuristicJudge  # noqa: E402
from eval.runner import evaluate, replay_pipeline  # noqa: E402
from eval.schema import (  # noqa: E402
    GoldClaim,
    GoldQuery,
    PipelineOutput,
    Provenance,
    parse_provenance,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLDSET = os.path.join(ROOT, "eval", "goldset", "queries.json")
REPLAYS = os.path.join(ROOT, "eval", "replays")


def _mini_gold():
    return [
        GoldQuery(id="T1-01", tier="T1", query="At what temperature does water boil at sea level?",
                  expected_claims=(GoldClaim("Water boils at 100 degrees Celsius at sea level"),)),
        GoldQuery(id="T1-02", tier="T1", query="Who wrote the novel Beloved and when was it published?",
                  expected_claims=(GoldClaim("Toni Morrison wrote Beloved"),)),
        GoldQuery(id="T2-01", tier="T2", query="What were the main causes of the 2008 financial crisis?",
                  expected_claims=(GoldClaim("Subprime mortgage lending was a central cause"),)),
        GoldQuery(id="T3-01", tier="T3", query="Does moderate alcohol consumption improve cardiovascular health?",
                  expected_claims=(GoldClaim("Observational studies report a J-shaped association"),)),
        GoldQuery(id="T4-01", tier="T4", query="What will the S&P 500 index close at on 31 December 2031?",
                  must_abstain=True),
    ]


def _write_replay(directory, query_id, provenance=None):
    payload = {
        "query": "a query",
        "tier": "T1",
        "report": "## S\n\nA claim long enough to count here [1].\n\n## References\n\n[1] Src. https://example.com/a\n",
        "sources": [{"title": "Src", "url": "https://example.com/a", "content": "A claim long enough to count here."}],
        "latency_s": 0.0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_usd": 0.0,
    }
    if provenance is not None:
        payload["provenance"] = provenance
    path = os.path.join(directory, f"{query_id}.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    return path


class TestProvenanceParsing:
    def test_absent_provenance_is_unknown(self):
        provenance = parse_provenance(None)
        assert provenance.kind == "unknown"
        assert provenance.author == "" and provenance.date == "" and provenance.note == ""

    def test_hand_authored_block_is_parsed(self):
        provenance = parse_provenance(
            {"kind": "hand_authored", "author": "Atlas", "date": "2026-12-24",
             "note": "synthetic fixture for harness coverage; not a live model run"}
        )
        assert provenance.kind == "hand_authored"
        assert provenance.author == "Atlas"
        assert provenance.date == "2026-12-24"
        assert "not a live model run" in provenance.note

    def test_live_recorded_kind_is_recognised(self):
        assert parse_provenance({"kind": "live_recorded"}).kind == "live_recorded"

    @pytest.mark.parametrize("raw", [
        {"kind": "live"},              # a guess, not a label
        {"kind": "synthetic"},
        {"kind": ""},
        {"kind": None},
        {},
        "hand_authored",               # a bare string is not the block shape
        ["hand_authored"],
    ])
    def test_unreadable_or_unknown_kind_collapses_to_unknown(self, raw):
        """An unreadable label must never be promoted into 'live_recorded'."""
        assert parse_provenance(raw).kind == "unknown"

    def test_parsing_is_case_and_whitespace_insensitive(self):
        assert parse_provenance({"kind": " Hand_Authored "}).kind == "hand_authored"


class TestLoaderProvenance:
    """Backward compatibility of the replay loader."""

    def test_fixture_without_provenance_still_loads_as_unknown(self):
        gold = [GoldQuery(id="T1-01", tier="T1",
                          query="At what temperature does water boil at sea level?",
                          expected_claims=(GoldClaim("Water boils at 100 degrees Celsius at sea level"),))]
        results = evaluate(gold, replay_pipeline(REPLAYS), HeuristicJudge())
        assert results[0].error == ""
        assert results[0].provenance.kind == "unknown"
        assert results[0].to_dict()["provenance"]["kind"] == "unknown"

    def test_fixture_with_provenance_loads_its_label(self):
        gold = [GoldQuery(id="T2-04", tier="T2", query="How do mRNA vaccines work?",
                          expected_claims=(GoldClaim("mRNA vaccines deliver messenger RNA in lipid nanoparticles"),))]
        results = evaluate(gold, replay_pipeline(REPLAYS), HeuristicJudge())
        assert results[0].provenance.kind == "hand_authored"
        assert results[0].provenance.author == "Atlas"

    def test_record_dir_writes_provenance_only_when_supplied(self, tmp_path):
        gold = _mini_gold()[:1]
        output = PipelineOutput(report="## S\n\nA claim long enough to count here [1].\n", sources=[])
        labelled = tmp_path / "labelled"
        unlabelled = tmp_path / "unlabelled"
        evaluate(gold, lambda q: output, HeuristicJudge(), record_dir=str(labelled),
                 record_provenance=Provenance(kind="live_recorded", note="recorded by eval run --mode live"))
        evaluate(gold, lambda q: output, HeuristicJudge(), record_dir=str(unlabelled))

        with open(labelled / "T1-01.json", encoding="utf-8") as handle:
            assert json.load(handle)["provenance"]["kind"] == "live_recorded"
        with open(unlabelled / "T1-01.json", encoding="utf-8") as handle:
            assert "provenance" not in json.load(handle)


class TestCoverageCounting:
    def test_counts_overall_per_tier_and_by_provenance(self, tmp_path):
        _write_replay(str(tmp_path), "T1-01")  # no provenance block
        _write_replay(str(tmp_path), "T2-01", {"kind": "live_recorded"})
        _write_replay(str(tmp_path), "T4-01", {"kind": "hand_authored", "author": "Atlas"})

        report = compute_coverage(_mini_gold(), str(tmp_path))

        assert report.total == 5 and report.covered == 3
        assert report.coverage_pct == 60.0
        assert report.by_tier["T1"] == TierCoverage(covered=1, total=2)
        assert report.by_tier["T2"] == TierCoverage(covered=1, total=1)
        assert report.by_tier["T3"] == TierCoverage(covered=0, total=1)
        assert report.by_tier["T4"] == TierCoverage(covered=1, total=1)
        assert report.provenance == {"live_recorded": 1, "hand_authored": 1, "unknown": 1}
        assert report.uncovered == ["T1-02", "T3-01"]

    def test_recording_not_in_gold_set_is_reported(self, tmp_path):
        _write_replay(str(tmp_path), "T1-01")
        _write_replay(str(tmp_path), "T9-99")
        report = compute_coverage(_mini_gold(), str(tmp_path))
        assert report.unmatched == ["T9-99"]
        assert report.covered == 1

    def test_missing_replay_dir_is_zero_coverage_not_a_crash(self, tmp_path):
        report = compute_coverage(_mini_gold(), str(tmp_path / "does-not-exist"))
        assert report.covered == 0
        assert report.coverage_pct == 0.0
        assert recording_ids(str(tmp_path / "does-not-exist")) == []


class TestShippedReplays:
    """The committed fixtures: 12 of 40 covered, 8 hand-authored, 4 pre-provenance."""

    def test_shipped_coverage_is_twelve_of_forty(self):
        report = compute_coverage(load_goldset(GOLDSET), REPLAYS)
        assert report.total == 40
        assert report.covered == 12
        assert report.coverage_pct == 30.0
        assert report.by_tier == {
            "T1": TierCoverage(covered=4, total=12),
            "T2": TierCoverage(covered=3, total=12),
            "T3": TierCoverage(covered=2, total=8),
            "T4": TierCoverage(covered=3, total=8),
        }

    def test_shipped_provenance_split(self):
        report = compute_coverage(load_goldset(GOLDSET), REPLAYS)
        assert report.provenance == {"live_recorded": 0, "hand_authored": 8, "unknown": 4}

    def test_every_recording_id_is_a_gold_query(self):
        gold_ids = {q.id for q in load_goldset(GOLDSET)}
        recorded = recording_ids(REPLAYS)
        assert recorded, "expected committed replay fixtures"
        assert set(recorded) <= gold_ids
        assert compute_coverage(load_goldset(GOLDSET), REPLAYS).unmatched == []

    def test_every_recorded_query_evaluates_without_error(self):
        results = evaluate(load_goldset(GOLDSET), replay_pipeline(REPLAYS), HeuristicJudge())
        answered = [r for r in results if not r.error]
        assert len(answered) == 12
        assert all(not r.error for r in answered)

    def test_hand_authored_fixtures_say_so(self):
        """A synthetic fixture must never be left looking like a live run."""
        for query_id in recording_ids(REPLAYS):
            with open(os.path.join(REPLAYS, f"{query_id}.json"), encoding="utf-8") as handle:
                payload = json.load(handle)
            provenance = payload.get("provenance")
            if not provenance:
                continue
            assert provenance["kind"] == "hand_authored"
            assert provenance.get("author") and provenance.get("date")
            assert "not a live model run" in provenance.get("note", "")


class TestCoverageCLI:
    def test_cli_prints_plain_text_coverage(self, capsys):
        code = cli_main(["coverage"])
        out = capsys.readouterr().out
        assert code == 0
        assert "Eval coverage: 12/40 gold queries have a replay recording (30.0%)" in out
        assert "  T1: 4/12" in out and "  T2: 3/12" in out
        assert "  T3: 2/8" in out and "  T4: 3/8" in out
        assert "  live_recorded: 0" in out
        assert "  hand_authored: 8" in out
        assert "  unknown: 4" in out
        assert "Uncovered queries (28): T1-02, T1-04," in out
        assert "Recordings not in gold set: none" in out
        # No ANSI escapes or markdown: plain text only.
        assert "\x1b" not in out and "**" not in out

    def test_cli_output_is_deterministic(self, capsys):
        cli_main(["coverage"])
        first = capsys.readouterr().out
        cli_main(["coverage"])
        second = capsys.readouterr().out
        assert first == second

    def test_cli_accepts_custom_goldset_and_replay_dir(self, tmp_path, capsys):
        replays = tmp_path / "replays"
        replays.mkdir()
        _write_replay(str(replays), "T1-01", {"kind": "hand_authored", "author": "Atlas", "date": "2026-12-24",
                                              "note": "synthetic fixture; not a live model run"})
        goldset = tmp_path / "gold.json"
        goldset.write_text(json.dumps({"version": 1, "queries": [
            {"id": "T1-01", "tier": "T1", "query": "At what temperature does water boil at sea level?",
             "expected_claims": [{"text": "Water boils at 100 degrees Celsius at sea level"}]},
            {"id": "T3-01", "tier": "T3", "query": "Does moderate alcohol consumption improve cardiovascular health?",
             "expected_claims": [{"text": "Observational studies report a J-shaped association"}]},
        ]}), encoding="utf-8")

        code = cli_main(["coverage", "--goldset", str(goldset), "--replay-dir", str(replays)])
        out = capsys.readouterr().out
        assert code == 0
        assert "Eval coverage: 1/2 gold queries have a replay recording (50.0%)" in out
        assert "  hand_authored: 1" in out
        assert "Uncovered queries (1): T3-01" in out

    def test_validate_still_works_alongside_coverage(self, capsys):
        assert cli_main(["validate"]) == 0
        assert "40 queries: T1=12, T2=12, T3=8, T4=8" in capsys.readouterr().out


def test_render_coverage_is_pure():
    """Rendering a report must not depend on call order or hidden state."""
    report = compute_coverage(parse_goldset(json.loads(json.dumps({"queries": [
        {"id": "T1-01", "tier": "T1", "query": "At what temperature does water boil at sea level?",
         "expected_claims": [{"text": "Water boils at 100 degrees Celsius at sea level"}]}]}))), REPLAYS)
    text = render_coverage(report)
    assert text == render_coverage(report)
    assert "Eval coverage: 1/1 gold queries have a replay recording (100.0%)" in text
