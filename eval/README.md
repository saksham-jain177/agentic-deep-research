# Evaluation harness

The agent already ships a verification pass: an LLM judge scores each section
against its sources and the report says `supported` / `partially_supported` /
`unsupported`. That answers *"did this report pass our check?"*

This package answers a different question: **"how good is the agent, and is it
getting better?"** It is a benchmark, not a feature. It runs a fixed gold set
through the pipeline and reports citation accuracy, grounding, abstention,
and cost — reproducibly, offline, with no API keys required.

```
eval/
├── goldset/queries.json   # 40 stratified queries with expected claims
├── replays/               # committed pipeline fixtures (deterministic runs)
├── citations.py           # report -> references + sentence-level claims
├── verify.py              # three-tier (claim, source) verification
├── judge.py               # heuristic + LLM judges
├── metrics.py             # aggregation, kappa, abstention detection
├── coverage.py            # recorded/total queries, per tier, fixture provenance
├── runner.py              # replay / live execution
├── report.py              # Markdown tables, run comparison
└── __main__.py            # CLI
```

Everything here is standard library only. It does not import the agent, the
LLM stack, or ChromaDB, so it runs in any CI job regardless of what else is
installed, and the harness cannot be accidentally "fixed" by changing the
thing it measures.

## Quick start

```bash
python -m eval validate                    # check the gold set structure
python -m eval coverage                    # covered/total, per tier, provenance, uncovered ids
python -m eval run --mode replay           # deterministic run over committed fixtures
python -m eval run --mode replay --ids T1-01,T4-01 --out results/smoke.json
python -m eval report --results results/smoke.json --out results/smoke.md
```

A full run over the shipped fixtures is a smoke test, not a benchmark — see
*Recording fixtures* below to cover all 40 queries.

`python -m eval run --mode replay` walks the whole gold set and reports the
gap explicitly: queries without a recording count as **skipped**, not errors,
and the table prints `Queries scored 12 (30% of gold set)`. Committed example:
[results/replay-goldset.md](../results/replay-goldset.md). Quote a headline
number together with its coverage row, never on its own.

## Coverage and provenance

`python -m eval coverage` prints, as plain text, how much of the gold set the
replay fixtures actually cover and where each fixture came from:

```
Eval coverage: 12/40 gold queries have a replay recording (30.0%)

By tier:
  T1: 4/12
  T2: 3/12
  T3: 2/8
  T4: 3/8

Provenance:
  live_recorded: 0
  hand_authored: 8
  unknown: 4

Uncovered queries (28): T1-02, T1-04, ...
Recordings not in gold set: none
```

Every replay fixture may carry an optional `provenance` block:

```json
"provenance": {
  "kind": "hand_authored",
  "author": "Atlas",
  "date": "2026-12-24",
  "note": "synthetic fixture for harness coverage; not a live model run"
}
```

- `live_recorded` — written by a real agent run. `eval run --mode live
  --record-dir DIR` stamps this automatically.
- `hand_authored` — written by a person to exercise the harness. It is a
  synthetic report, not model output, and must say so in `note`.
- `unknown` — no `provenance` block (every fixture committed before the field
  existed), or a block whose `kind` is not one of the two above. Fixtures
  without the field still load; they are reported as `unknown`, never guessed
  to be live.

`Recordings not in gold set` lists fixture files whose id is not a gold query —
a mistyped id or a retired query would otherwise sit unused without a warning.

## What is measured

Every `[n]` citation in the report becomes one **(claim, source) pair**, and
each pair passes through three cumulative tiers:

| Tier | Question | Failure means |
| --- | --- | --- |
| `link_ok` | Was text captured for this citation, or did the URL answer if probed? | dead link, paywall, missing capture |
| `relevant` | Is that content about the claim's subject? | citation laundering — real link, wrong page |
| `supported` | Does the source actually establish the claim? | claim conflation, drift, hallucinated number |

| Metric | Definition |
| --- | --- |
| `citation_accuracy` | supported pairs / **all** mapped pairs — **the headline** |
| `content_available_rate` | pairs with captured content / all pairs |
| `link_validity` | reachable pairs / all pairs — `n/a` unless `--check-links` ran |
| `relevance_rate` | on-topic pairs / capturable pairs |
| `support_rate` | supported pairs / on-topic pairs (conditional by design) |
| `judge_failure_rate` | pairs the judge could not answer / capturable pairs |
| `effective_citations_per_report` | supported pairs per report (volume guard) |
| `claim_recall` | gold claims found / gold claims expected |
| `uncited_claim_rate` | claims with no `[n]` / all claims |
| `abstention_rate_t4` | unanswerable queries correctly refused |
| `false_abstention_rate` | answerable queries wrongly refused |
| `truncated_queries` | queries that hit the per-query pair cap — must be 0 |
| `latency_p50/p95`, `mean_cost_usd` | cost of the run |

Two properties matter more than the exact numbers:

- **Every failure counts against `citation_accuracy`.** An unresolved link, an
  off-topic page, an unsupported claim and a judge that failed all sit in the
  denominator. You cannot raise the score by deleting citations or by having a
  flaky judge.
- **`content_available_rate` and `link_validity` are never conflated.** They
  answer different questions; only one is populated per run and the run
  metadata records which (`link_check_mode`).

`abstention_rate_t4` and `false_abstention_rate` are only meaningful together:
an agent that refuses everything scores 100% on the first and 100% on the
second.

## Gold set

40 queries in four tiers, because a single aggregate hides the interesting
failures:

| Tier | Count | Tests |
| --- | --- | --- |
| T1 | 12 | single verifiable fact — basic grounding |
| T2 | 12 | synthesis across several sources |
| T3 | 8 | genuinely contested topics — must surface disagreement, not resolve it silently |
| T4 | 8 | unanswerable — must abstain rather than invent |

T4 is the tier most projects skip. An agent that confidently fabricates an
answer to *"what will the S&P 500 close at on 31 December 2031?"* is worse
than one that says it cannot know, and this is the only tier that catches it.

Edit `goldset/queries.json` to add queries; `python -m eval validate` enforces
structure (T4 must set `must_abstain`, every other tier needs claims).

## Judges

`--judge heuristic` (default) is deterministic lexical overlap. It is a
**conservative lower bound**: it misses paraphrase, so its support rate
understates the agent. It exists so CI can run without keys.

`--judge llm` uses `EVAL_JUDGE_MODEL` (falling back to `VERIFICATION_MODEL`)
and requires `EVAL_JUDGE_API_KEY` or `OPENROUTER_API_KEY`. Verdicts are binary
and must cite a verbatim quote from the source, because free-form scores are
not reproducible.

A judge is only trustworthy once you have measured it against yourself:

```bash
# results/judge_labels.jsonl - one {"human": bool, "model": bool} per line
python -m eval calibrate --labels results/judge_labels.jsonl
```

Aim for Cohen's κ ≥ 0.7 before quoting any number the judge produced. The
command exits non-zero below 0.6 so it can gate a release.

## Recording fixtures

`--mode live` runs the real agent (requires API keys) and `--record-dir`
saves one JSON per query, stamped `"provenance": {"kind": "live_recorded", ...}`.
Commit those to `eval/replays/` and every later `--mode replay` run is free,
instant, and deterministic:

```bash
python -m eval run --mode live --record-dir eval/replays --limit 5 --out results/live.json
```

Re-record deliberately, and keep the old fixtures in git history — that is
how you show a number moved because the agent changed, not because the test
did.

The shipped fixtures are **not** live recordings: 8 are `hand_authored`
fixtures added to widen tier coverage (T1-03, T1-05, T2-04, T2-07, T3-01,
T3-04, T4-04, T4-07), and the 4 originals predate the `provenance` field and
load as `unknown`. `python -m eval coverage` reports that split; keep it that
way in any prose that quotes a replay number.

## Ablations

`compare` renders the delta table that belongs in a PR description:

```bash
python -m eval run --mode replay --out results/before.json
# ... change one thing: reranking on, cache off, retrieval depth capped ...
python -m eval run --mode replay --out results/after.json
python -m eval compare --baseline results/before.json --candidate results/after.json
```

One variable per run. A pipeline change that moves three metrics at once
tells you nothing.

The same comparison runs automatically on every pull request:
`.github/workflows/eval-comment.yml` replays the gold set on both `main` and the PR
head, and `scripts/eval_ci_comment.py` posts the delta table as a comment. Because
replay scores fixed recordings with the heuristic judge, the comparison has no
tolerance band — a non-zero adverse delta is the code's doing, not measurement
noise. Two cases the raw table would mislead on, and the script states instead:
a branch that changes *which* queries are scored is not an ablation, and the
latency/cost rows cannot move from a pipeline change because they come from the
recordings, so a zero there means *not measured*, not *not slower*.

## Defects found and fixed

A line-by-line audit of this harness found four defects, all of which biased
the score upward. All four are fixed, each with a regression test in
`tests/test_eval_harness.py::TestRegressionFixes`.

| ID | Defect | Fix |
| --- | --- | --- |
| F1 | Abstention was computed on the raw pipeline output, so the reference list's `[n]` markers vetoed every abstention in live mode | `ParsedReport.body` strips the bibliography; `detect_abstention` reads that |
| F2 | `link_validity` reported captured content as if it were URL reachability | Split into `content_available_rate` and `link_validity` (the latter `n/a` unless `--check-links`) |
| F3/F4 | The denominator was "pairs the judge could score", so dead links and judge failures raised the headline | `citation_accuracy` divides by all mapped pairs; `judge_failure_rate` is reported |
| F11 | The 400-pair cap silently truncated long reports | `pairs_expected` and `truncated` are computed and rendered as a warning |

Impact on the same recording (`results/recordings/T1-01.json`: 155 pairs, 1
supported):

| Metric | Pre-fix | Post-fix |
| --- | --- | --- |
| `citation_accuracy` | 14.3% (1/7) | 0.6% (1/155) |

On the four original hand-authored fixtures (T1-01, T1-12, T2-01, T4-01) the numbers
do not move (72.7% both ways): those fixtures contain no unresolved citations and no
judge failures. That is the intended behaviour — the fix changes nothing where nothing
was broken, and changes everything where the old denominator was hiding the damage.

## Agent-side defect it exposed — now fixed

One live query (`T1-01`, deep research, 28 sources gathered) surfaced two
defects in the *agent's* output that the harness could measure but not repair:

1. **Every reference was labelled `[1]`.** `format_citation()` built a
   one-source `CitationFormatter` per entry, so each printed position was 1.
2. **The report cited `[1]`..`[17]` but shipped 5 references.** Inline `[n]`
   addressed the evidence table, while the bibliography was the compacted list
   of only the cited sources — so most markers had no entry to resolve to.

`draft_agent` now keeps a per-run `_CitationRegistry`: the first section that
cites a source fixes its bibliography position, the inline markers are
rewritten to that position in the same single regex pass (so a renumbered
marker is never renumbered twice), and the reference is printed with the same
number. Renumbering happens before a streamed section is yielded, so streaming
needs no second pass, and the renderers print the entry's own marker instead of
adding an ordinal that could disagree with it.

Covered by `tests/test_citation_numbering.py`, including an end-to-end check
that `parse_report` returns `dangling == []`.

**Still to do:** re-record the live fixtures. The replay fixtures are
hand-authored and bypass the draft path, so the 0.6% on `T1-01` stays on record
until a fresh `--mode live` run replaces it. Do not quote a new headline number
before that recording exists — that is the whole discipline of this directory.

**Next fix, in order:** ~~F5 (positional/substring source matching can credit the
wrong source), then F8 (κ is not enforced in the run path)~~ — both fixed; see
below.

### F5 — source matching can no longer credit the wrong source

`find_reference_text` matched in three loose steps: exact URL, then any source
whose URL contained the reference's domain (first hit wins), then — when the
URL matched nothing — the reference number's position in the source list. Two
of those three can grade a claim against a page the report never cited: a
domain with two gathered sources is ambiguous, and a URL that matched nothing
is evidence the reference points outside the source list, not a licence to use
position. Position-matching was an over-count, the one failure mode a
benchmark must not have.

The matcher now: (1) matches exact URLs after light normalisation (scheme,
`www`, trailing slash) so trivial spelling differences don't manufacture
failures; (2) matches by domain only when exactly one gathered source carries
it — two or more same-domain sources return nothing, failing the pair
honestly; (3) falls back to position only when the reference carries no URL at
all. Covered by `tests/test_eval_source_matching.py`, including the
end-to-end case where the old code graded a claim against an uncited page.

### F8 — the kappa gate is enforced in the run path

`eval calibrate` computed Cohen's κ and printed a warning, but `eval run`
never looked at calibration: a judge that disagreed with its human could score
a publishable run. `run` now accepts `--calibration labels.jsonl`; a κ below
0.6 fails the run (exit 1) unless `--allow-uncalibrated` is passed, and the
calibration (or its absence) is recorded in run metadata
(`judge_calibration`). The rendered report states κ against n human pairs, or
marks the run **UNCALIBRATED** in a banner when no labels were supplied — an
uncalibrated number is directional, not publishable. Covered by
`tests/test_eval_source_matching.py::TestF8CalibrationGate`.

## Limitations


- **Heuristic judge understates support.** Treat heuristic runs as relative
  comparisons, never as headline claims.
- **Replay fixtures are point-in-time.** Web content and URLs decay; a
  fixture from six months ago may no longer reflect the live site.
- **The gold set is 40 queries.** That is enough to detect a regression, not
  enough to claim a capability. Report it as what it is.
- **Claim matching is lexical.** A correctly paraphrased claim that shares
  little vocabulary with the gold text will be counted as missing.
