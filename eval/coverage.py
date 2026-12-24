"""Replay coverage: which gold queries have a recording, and where it came from.

A replay over a 40-query gold set scores only the queries that have a fixture
in ``eval/replays/``. This module answers the question a score cannot answer
about itself: *how many* queries were scored, in which tiers, and whether each
fixture is a recording of the live agent or something a person wrote by hand.

The output is plain text and deterministic (fixed key order, ids in gold-set
order, sorted unmatched ids) so it can be pasted into a README or compared
between runs without diffing noise.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

from .schema import (
    GoldQuery,
    PROVENANCE_HAND,
    PROVENANCE_KINDS,
    PROVENANCE_LIVE,
    PROVENANCE_UNKNOWN,
    Provenance,
    TIERS,
    parse_provenance,
)

REPLAY_SUFFIX = ".json"


@dataclass(frozen=True)
class TierCoverage:
    """How many gold queries in one tier have a replay recording."""

    covered: int
    total: int


@dataclass
class CoverageReport:
    """Coverage of the gold set by replay recordings."""

    total: int
    covered: int
    by_tier: Dict[str, TierCoverage] = field(default_factory=dict)
    provenance: Dict[str, int] = field(default_factory=dict)
    uncovered: List[str] = field(default_factory=list)
    # Recording file names whose id is not in the gold set at all. A non-empty
    # list means a fixture is silently unused, or an id was mistyped.
    unmatched: List[str] = field(default_factory=list)

    @property
    def coverage_pct(self) -> float:
        if not self.total:
            return 0.0
        return round(100.0 * self.covered / self.total, 1)


def recording_ids(replay_dir: str) -> List[str]:
    """Sorted ids of the ``<query-id>.json`` recordings in ``replay_dir``."""
    if not os.path.isdir(replay_dir):
        return []
    return sorted(name[: -len(REPLAY_SUFFIX)] for name in os.listdir(replay_dir) if name.endswith(REPLAY_SUFFIX))


def read_provenance(replay_dir: str, query_id: str) -> Provenance:
    """Provenance of one recording; unreadable or absent metadata is ``unknown``."""
    path = os.path.join(replay_dir, f"{query_id}{REPLAY_SUFFIX}")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return Provenance()
    if not isinstance(payload, dict):
        return Provenance()
    return parse_provenance(payload.get("provenance"))


def compute_coverage(queries: Sequence[GoldQuery], replay_dir: str) -> CoverageReport:
    """Count covered queries overall, per tier, and by fixture provenance."""
    recorded = set(recording_ids(replay_dir))
    gold_ids = [q.id for q in queries]

    by_tier = {tier: TierCoverage(covered=0, total=0) for tier in TIERS}
    provenance = {kind: 0 for kind in PROVENANCE_KINDS}
    uncovered: List[str] = []
    covered = 0

    for query in queries:
        bucket = by_tier.get(query.tier) or TierCoverage(covered=0, total=0)
        is_covered = query.id in recorded
        by_tier[query.tier] = TierCoverage(
            covered=bucket.covered + (1 if is_covered else 0),
            total=bucket.total + 1,
        )
        if is_covered:
            covered += 1
            kind = read_provenance(replay_dir, query.id).kind
            provenance[kind if kind in provenance else PROVENANCE_UNKNOWN] += 1
        else:
            uncovered.append(query.id)

    unmatched = sorted(recorded - set(gold_ids))
    return CoverageReport(
        total=len(queries),
        covered=covered,
        by_tier=by_tier,
        provenance=provenance,
        uncovered=uncovered,
        unmatched=unmatched,
    )


def render_coverage(report: CoverageReport) -> str:
    """Plain-text, deterministic rendering of a :class:`CoverageReport`."""
    lines = [
        f"Eval coverage: {report.covered}/{report.total} gold queries have a replay recording "
        f"({report.coverage_pct:.1f}%)",
        "",
        "By tier:",
    ]
    for tier in TIERS:
        bucket = report.by_tier.get(tier, TierCoverage(covered=0, total=0))
        lines.append(f"  {tier}: {bucket.covered}/{bucket.total}")

    lines += ["", "Provenance:"]
    for kind in (PROVENANCE_LIVE, PROVENANCE_HAND, PROVENANCE_UNKNOWN):
        lines.append(f"  {kind}: {report.provenance.get(kind, 0)}")

    lines += [
        "",
        f"Uncovered queries ({len(report.uncovered)}): "
        + (", ".join(report.uncovered) if report.uncovered else "none"),
        "Recordings not in gold set: " + (", ".join(report.unmatched) if report.unmatched else "none"),
    ]
    return "\n".join(lines)
