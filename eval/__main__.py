"""CLI for the evaluation harness.

    python -m eval validate
    python -m eval coverage
    python -m eval run --mode replay --out results/baseline.json
    python -m eval run --mode live --record-dir eval/replays --limit 5
    python -m eval report --results results/baseline.json --out results/baseline.md
    python -m eval compare --baseline results/baseline.json --candidate results/rerank.json
    python -m eval calibrate --labels results/judge_labels.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional

from .coverage import compute_coverage, render_coverage
from .goldset import load_goldset, tier_counts, validate_goldset
from .judge import HeuristicJudge, build_openrouter_judge
from .metrics import load_calibration
from .report import compare_runs, render_markdown
from .runner import RunMetadata, build_payload, evaluate, live_pipeline, replay_pipeline, save_payload
from .schema import PROVENANCE_LIVE, Provenance
from .verify import default_link_checker

DEFAULT_GOLDSET = os.path.join(os.path.dirname(__file__), "goldset", "queries.json")
DEFAULT_REPLAY_DIR = os.path.join(os.path.dirname(__file__), "replays")


def _judge(args):
    if args.judge == "heuristic":
        return HeuristicJudge()
    judge = build_openrouter_judge()
    if judge is None:
        print(
            "warning: no judge API key found (set EVAL_JUDGE_API_KEY or OPENROUTER_API_KEY); "
            "falling back to the heuristic judge, which understates support.",
            file=sys.stderr,
        )
        return HeuristicJudge()
    return judge


def cmd_coverage(args) -> int:
    queries = load_goldset(args.goldset)
    report = compute_coverage(queries, args.replay_dir)
    print(render_coverage(report))
    return 0


def cmd_validate(args) -> int:
    queries = load_goldset(args.goldset)
    problems = validate_goldset(queries)
    counts = tier_counts(queries)
    print(f"{len(queries)} queries: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    for problem in problems:
        print(f"  ! {problem}")
    return 1 if problems else 0


KAPPA_GATE = 0.6


def _resolve_calibration(args) -> Optional[Dict[str, object]]:
    """Load judge/human labels when ``--calibration`` was given (F8).

    Returns the calibration dict to embed in run metadata, or None when no
    labels were supplied. Exits the process (via SystemExit) when the judge
    fails the kappa gate and ``--allow-uncalibrated`` was not passed: a run
    scored by a judge that disagrees with its human must not silently become
    a publishable number.
    """
    if not getattr(args, "calibration", None):
        print(
            "note: no --calibration labels supplied; the run is scored by an "
            "uncalibrated judge and will be marked as such",
            file=sys.stderr,
        )
        return None
    report = load_calibration(args.calibration)
    kappa = report.get("cohen_kappa")
    if kappa is None or report.get("n", 0) == 0:
        print(
            f"error: calibration file {args.calibration} contains no usable labels",
            file=sys.stderr,
        )
        raise SystemExit(2)
    if kappa < KAPPA_GATE and not getattr(args, "allow_uncalibrated", False):
        print(
            f"error: judge kappa {kappa} is below the {KAPPA_GATE} gate - the judge is "
            "not reliable enough to score a publishable run. Re-calibrate or pass "
            "--allow-uncalibrated to record the run anyway.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if kappa < KAPPA_GATE:
        print(
            f"warning: judge kappa {kappa} is below the {KAPPA_GATE} gate; the run is "
            "recorded with the failing calibration attached",
            file=sys.stderr,
        )
    return report


def cmd_run(args) -> int:
    queries = load_goldset(args.goldset)
    tiers = [t.strip().upper() for t in args.tiers.split(",")] if args.tiers else None

    pipeline = replay_pipeline(args.replay_dir) if args.mode == "replay" else live_pipeline()
    judge = _judge(args)
    link_checker = default_link_checker if args.check_links else None

    if args.mode == "replay" and not os.path.isdir(args.replay_dir):
        print(f"error: replay directory not found: {args.replay_dir}", file=sys.stderr)
        return 2

    calibration = _resolve_calibration(args)

    # Only a live run is a recording of the agent. A replay written back with
    # --record-dir is a copy of a fixture and is recorded without a provenance
    # label (it loads back as unknown) rather than being relabelled as live.
    record_provenance = None
    if args.record_dir and args.mode == "live":
        record_provenance = Provenance(
            kind=PROVENANCE_LIVE,
            author="",
            date="",
            note="recorded by eval run --mode live --record-dir",
        )

    results = evaluate(
        queries,
        pipeline,
        judge,
        link_checker=link_checker,
        tiers=tiers,
        limit=args.limit,
        record_dir=args.record_dir,
        ids=[i.strip() for i in args.ids.split(",")] if args.ids else None,
        record_provenance=record_provenance,
    )

    payload = build_payload(
        results,
        RunMetadata(
            mode=args.mode,
            judge_name=getattr(judge, "name", "unknown"),
            notes=args.notes or "",
            link_check_mode="http" if args.check_links else "captured_content",
            judge_calibration=calibration,
        ),
    )
    save_payload(payload, args.out)
    print(render_markdown(payload))
    print(f"\nWrote {args.out}")
    return 0


def cmd_report(args) -> int:
    with open(args.results, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    markdown = render_markdown(payload, title=args.title)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(markdown + "\n")
        print(f"Wrote {args.out}")
    else:
        print(markdown)
    return 0


def cmd_compare(args) -> int:
    with open(args.baseline, "r", encoding="utf-8") as handle:
        baseline = json.load(handle)
    with open(args.candidate, "r", encoding="utf-8") as handle:
        candidate = json.load(handle)
    table = compare_runs(baseline, candidate)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(table + "\n")
        print(f"Wrote {args.out}")
    else:
        print(table)
    return 0


def cmd_calibrate(args) -> int:
    report = load_calibration(args.labels)
    print(json.dumps(report, indent=2))
    kappa = report.get("cohen_kappa")
    if kappa is None:
        print("warning: no labels found", file=sys.stderr)
        return 1
    if kappa < 0.6:
        print("warning: kappa below 0.6 - the judge is not reliable enough to publish", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eval", description="Deep Research Agent evaluation harness")
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate", help="check the gold set for structural problems")
    validate.add_argument("--goldset", default=DEFAULT_GOLDSET)
    validate.set_defaults(func=cmd_validate)

    coverage = sub.add_parser("coverage", help="which gold queries have a replay recording, and its provenance")
    coverage.add_argument("--goldset", default=DEFAULT_GOLDSET)
    coverage.add_argument("--replay-dir", default=DEFAULT_REPLAY_DIR)
    coverage.set_defaults(func=cmd_coverage)

    run = sub.add_parser("run", help="evaluate the agent against the gold set")
    run.add_argument("--mode", choices=("replay", "live"), default="replay")
    run.add_argument("--goldset", default=DEFAULT_GOLDSET)
    run.add_argument("--replay-dir", default=DEFAULT_REPLAY_DIR)
    run.add_argument("--record-dir", default=None, help="save pipeline outputs as replay fixtures")
    run.add_argument("--judge", choices=("heuristic", "llm"), default="heuristic")
    run.add_argument("--check-links", action="store_true", help="HTTP-check every cited URL (slow, networked)")
    run.add_argument("--tiers", default=None, help="comma-separated subset, e.g. T1,T4")
    run.add_argument("--ids", default=None, help="comma-separated query ids, e.g. T1-01,T4-03")
    run.add_argument("--limit", type=int, default=None)
    run.add_argument("--notes", default="")
    run.add_argument("--out", default=os.path.join("results", "latest.json"))
    run.add_argument(
        "--calibration",
        default=None,
        help="JSONL of human/model judge labels; enforces the kappa gate (F8)",
    )
    run.add_argument(
        "--allow-uncalibrated",
        action="store_true",
        help="record the run even when the calibration gate fails (failing kappa is stored)",
    )
    run.set_defaults(func=cmd_run)

    report = sub.add_parser("report", help="render a saved run as Markdown")
    report.add_argument("--results", required=True)
    report.add_argument("--out", default=None)
    report.add_argument("--title", default="Deep Research Agent - Evaluation")
    report.set_defaults(func=cmd_report)

    compare = sub.add_parser("compare", help="delta table between two runs")
    compare.add_argument("--baseline", required=True)
    compare.add_argument("--candidate", required=True)
    compare.add_argument("--out", default=None)
    compare.set_defaults(func=cmd_compare)

    calibrate = sub.add_parser("calibrate", help="judge/human agreement from a JSONL label file")
    calibrate.add_argument("--labels", required=True)
    calibrate.set_defaults(func=cmd_calibrate)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
