# Deep Research AI Agent

Generate comprehensive research reports on any topic using AI-powered web search and synthesis.

[![Tests](https://github.com/saksham-jain177/agentic-deep-research/actions/workflows/test.yml/badge.svg)](https://github.com/saksham-jain177/agentic-deep-research/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-FF4B4B.svg)](https://streamlit.io)

## Why this and not GPT-Researcher or ChatGPT Deep Research?

Those optimise for a readable report; this one optimises for a **defensible** one, and
measures the difference. It scores its own citations against a fixed 40-query gold set,
publishes the command that reproduces every number in this README, and prints the
coverage alongside the score — so a measurement over 12 recorded queries is labelled 30%,
not passed off as the whole benchmark. The visible consequence is the boring one that
matters: abstention is graded, contradictions are surfaced instead of averaged, and a
citation that does not establish its claim costs the run a point.

## What a run produces

A real report from the one live recording in the repo
([`results/recordings/T1-01.json`](results/recordings/T1-01.json): gold-set query T1-01,
model `nvidia/nemotron-3-ultra-550b-a55b:free`, 28 sources gathered, 320 s), excerpted
verbatim from its Key Findings and from the verification block it shipped with:

```markdown
1. At standard sea-level atmospheric pressure, pure water boils at 100 °C (212 °F), a threshold where its vapor pressure equals the surrounding atmospheric pressure [5,6,10,13,14].
2. The boiling point declines linearly with increasing elevation because reduced atmospheric pressure lowers the vapor pressure required for bubble formation, with an approximate decrease of 1 °F per 500 ft of ascent [7,8,11,12].
3. Empirical data indicate that at 5,000 ft above sea level water boils at approximately 203 °F (95 °C), demonstrating the practical significance of this pressure–temperature relationship [12].

## Verification Summary
3/6 sections fully supported by gathered sources.
- **Abstract**: supported (citation coverage: 100%)
- **Introduction**: supported (citation coverage: 100%)
- **Literature Review**: partially_supported (citation coverage: 50%)
- **Key Findings**: supported (citation coverage: 100%)
- **Analysis**: partially_supported (citation coverage: 17%)
- **Conclusion**: partially_supported (citation coverage: 29%)
```

The report arrives with its own verdict attached, and the verdict says half the sections are
only partially supported. That is the point of the project: you can see where it failed.

Read that recording honestly, as the repository does: it predates the citation-numbering fix
(every reference was printed as `[1]`, see `CHANGELOG.md`), so on today's harness it scores
**0.6% citation accuracy (1 supported pair of 155)** — recorded in `eval/README.md` — and the
replay fixtures are hand-authored, not live recordings (see [Evaluation](#evaluation)).

## How it works

1. **Search** — Queries Tavily API for relevant sources (filters out social media noise), with parallel variant queries and cross-encoder reranking
2. **Cache** — Stores results in ChromaDB with semantic search and smart TTL
3. **Extract** — Distills raw sources into a structured evidence table that grounds section prompts
4. **Synthesize** — LLM drafts structured reports in your chosen style; only failed sections are retried, not the whole report
5. **Export** — Download as PDF, Word, Markdown, or BibTeX

**Hosted app:** [deep-research-ai-agent.streamlit.app](https://deep-research-ai-agent.streamlit.app/)
is deployed on Streamlit Community Cloud, which currently puts it behind a Streamlit sign-in:
anonymous visitors get a login redirect (see `ROADMAP.md`). Two CLI paths that need no browser and
no sign-in, both free:

```bash
python stream_cli.py "impact of sugar on metabolic health" --deep --out report.md   # real run, your keys
python stream_cli.py --mock                                                         # offline demo, no keys at all
```

The first is the whole product in one command: it searches, drafts section by section with a live
verdict per section, and writes a Markdown report to `report.md`. The second stubs the model so you
can see the streaming and verification protocol before spending a credit.

**Keyless browser demo:** the same offline demo runs in the Streamlit UI locally, with no API keys
set at all (an explicit opt-in; the fixed climate/agriculture sample is labelled as demo content in
the app):

```bash
WEBAPP_MOCK_MODE=true streamlit run app.py
```

**Cost cap (opt-in):** set `MAX_RUN_COST_USD=0.50` (any non-negative number) and every live entry
point — the web app, the CLI, and the MCP server — refuses to start when the pre-run worst-case
estimate exceeds the cap, before a single API call is made (CLI exit code 2). Unset, nothing
changes; the offline demos (`--mock`, `WEBAPP_MOCK_MODE=true`) spend nothing and are never gated.
A malformed value fails closed rather than silently uncapping.

*(A recorded 60-second GIF embedded here would convert more visitors than either URL, and cannot
rot. Tracked in [ROADMAP.md](ROADMAP.md), P1.)*

## Output Quality Guarantees

Every generated report includes:
- **Verification Summary** — an LLM-as-a-Judge pass scores each section against its sources
  (supported / partially_supported / unsupported), lists unverified claims, and measures
  inline-citation coverage.
- **Conflicting Evidence** — claims that conflict across sources are detected and surfaced
  explicitly with severity ratings, never silently averaged.

Both passes degrade gracefully: if no judge model is configured, deterministic heuristics
take over so generation never blocks.

## Evaluation

The verification pass tells you whether a report passed the agent's own check. `eval/`
tells you whether the agent is actually getting better: it runs a fixed 40-query gold set
through the pipeline and reports citation accuracy, grounding, abstention, and cost.

**Coverage today is 12 of 40 queries (30%)** — `python -m eval coverage` prints the split:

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
```

`eval/replays/` holds **no recording of the live agent**. Eight fixtures carry an explicit
`hand_authored` provenance block; the other four (T1-01, T1-12, T2-01, T4-01) predate the
provenance field and are reported `unknown`, so they are not counted as live. The committed
run says the same in its table — `Queries scored: 12 (30% of gold set)`, `Skipped, not
attempted: 28` — and on those twelve synthetic fixtures the heuristic judge scores 86.2%
citation accuracy over 29 claim–source pairs ([`results/replay-goldset.md`](results/replay-goldset.md)).
The earlier 4-fixture slice — 72.7% over 11 pairs, `Queries scored: 4 (10% of gold set)` —
is still the number to quote for T1-01/T1-12/T2-01/T4-01 alone, and is reproduced exactly by
`python -m eval run --mode replay --ids T1-01,T1-12,T2-01,T4-01`. Fixture latency and cost
are not measurements on the hand-authored files, so those two rows are meaningless across
the mixed set (p50/p95 ignore zero latency; mean cost is diluted by zero-cost fixtures). No
number here is a 40-query benchmark; re-recording the live fixtures is P0 item 1 in
[ROADMAP.md](ROADMAP.md).

```bash
python -m eval validate                 # check the gold set
python -m eval coverage                 # covered/total, per-tier, provenance, uncovered ids
python -m eval run --mode replay        # deterministic run over committed fixtures
python -m eval report --results results/smoke.json --out results/smoke.md
```

Every `[n]` citation is scored through three cumulative tiers — the link resolves, the
page is on-topic, the page actually establishes the claim — so a failure is diagnosable
rather than just a low number. The gold set is stratified into verifiable facts,
synthesis, contested topics, and *unanswerable* queries, because an agent that invents an
answer to an unknowable question should score worse than one that abstains.

The harness is standard library only, needs no API keys, and is covered by its own
offline tests. It also provides `compare` for ablation runs (one variable at a time) and
`calibrate` for measuring LLM-judge agreement (Cohen's κ) against hand labels. Every pull
request replays the gold set against `main` and posts the delta table as a comment, so "this
change did not regress citation accuracy" is something you can read in the PR rather than take
on trust — and the comment says which rows replay cannot measure, and when a change to the scored
subset makes a delta meaningless. See [eval/README.md](eval/README.md) for the metric definitions
and methodology.

## Architecture

```mermaid
flowchart LR
    subgraph Input
        Q[Query]
        C[Config]
    end

    subgraph LangGraph["LangGraph Workflow"]
        R[Research Node]
        E[Evidence Extraction]
        D[Draft Node<br/>section-level retry]
        VJ[Verification Node<br/>LLM-as-a-Judge]
        CD[Contradiction Detector]
    end

    subgraph Storage
        V[(ChromaDB<br/>Vector Store)]
        CA[(Joblib Cache)]
    end

    subgraph External
        T[Tavily API]
        O[OpenRouter LLM]
    end

    Q --> R
    C --> D
    R --> |search| T
    R --> |check cache| V
    R --> |store| V
    R --> |cache query| CA
    R --> E
    E --> |evidence table| D
    D --> |generate| O
    D --> VJ
    D --> CD
    VJ --> OUT[Report + Verdicts]
    CD --> OUT
    OUT --> Export[PDF/Word/MD/BibTeX]
    OUT --> COST[Cost Dashboard<br/>tokens/$ per stage]
```

**Key Design Decisions:**

- **Two-node state machine**: Research and Draft are decoupled for testability
- **Vector memory with TTL**: News content expires in 3 days; evergreen in 30 days
- **Cross-encoder reranking**: Improves retrieval precision over raw similarity
- **Evidence table**: Sources are distilled into a structured evidence table that grounds section prompts and inline `[n]` citations (unsupported citations are dropped)
- **Parallel sub-queries**: Deep-research variant queries run concurrently via ThreadPoolExecutor
- **Section-level draft retry**: A validation failure regenerates only the failed section, not the whole report
- **Model fallback chain**: On an empty response, drafting retries the same model once with a larger output cap (`LLM_MAX_OUTPUT_TOKENS_CEILING`) — free reasoning models can spend the whole base budget on reasoning tokens and return no content — then moves down `OPENROUTER_FALLBACK_MODELS` and stays there once a fallback works. The web app prefers `openrouter/free` when it passes the startup completion probe
- **Domain filtering**: Excludes Reddit, Twitter, TikTok by default

## Quick Start

```bash
# Clone
git clone https://github.com/saksham-jain177/agentic-deep-research.git
cd agentic-deep-research

# Install
pip install -r requirements.txt

# Configure
cp .env.example .env
# Edit .env with your API keys

# Run
streamlit run app.py

# Or one command, to a file
python stream_cli.py "your research query" --deep --out report.md

# Or see it work with no keys and no spend
python stream_cli.py --mock

# Same offline demo in the browser, still no keys
WEBAPP_MOCK_MODE=true streamlit run app.py

# Or expose it to an AI agent over MCP (Claude Desktop, Cursor, ...)
python mcp_server.py
```

**Required API Keys:**

| Key                  | Provider                               | Purpose       |
| -------------------- | -------------------------------------- | ------------- |
| `TAVILY_API_KEY`     | [tavily.com](https://tavily.com)       | Web search    |
| `OPENROUTER_API_KEY` | [openrouter.ai](https://openrouter.ai) | LLM inference |

**Optional:**

```bash
ENABLE_VECTOR_STORE=true       # Enable ChromaDB caching
PREFER_CACHE_RESULTS=false     # Prefer cached over fresh results
LLM_MAX_OUTPUT_TOKENS=4000     # Per-call LLM output token cap (default 4000)
LLM_MAX_OUTPUT_TOKENS_CEILING=16000  # One larger retry when reasoning models return empty content
TOKEN_BUDGET_PER_REPORT=12000  # Total prompt-token budget; low-confidence evidence is trimmed to fit
OPENROUTER_FALLBACK_MODELS=    # Comma-separated fallback model chain for rate limits / empty responses
```

### Run it from an AI agent (MCP)

`mcp_server.py` speaks the [Model Context Protocol](https://modelcontextprotocol.io) over stdio, so any MCP client — Claude Desktop, Cursor, your own agent — can run a research job as a tool call and read the full report back. It wraps the same streaming pipeline the CLI and the web app use; nothing about those entry points changes, and it adds zero dependencies (the JSON-RPC 2.0 stdio transport is implemented in the file itself).

Register it with your client:

```json
{
  "mcpServers": {
    "agentic-deep-research": {
      "command": "python",
      "args": ["/path/to/agentic-deep-research/mcp_server.py"]
    }
  }
}
```

Two tools are exposed:

| Tool | What it does |
| --- | --- |
| `deep_research(query, deep, target_word_count, mock, out)` | Runs the pipeline and returns the full Markdown report — per-section verification verdicts, conflicting-evidence table, reference list. `mock: true` runs the stubbed offline pipeline (no keys, no spend) so an agent can smoke-test the integration before spending quota. The live path is gated by the same `MAX_RUN_COST_USD` cost cap as the web app. `out` saves the report into `results/` for later retrieval. |
| `read_report(path)` | Reads a saved Markdown report from `results/`. Sandboxed to that directory — no traversal, `.md` only. |

Protocol discipline is pinned by tests: tool execution runs with stdout redirected to stderr, so pipeline chatter can never corrupt the JSON-RPC frame stream, and a failing tool call returns a structured `isError` result instead of killing the server.

## Configuration

| Setting         | Options                               | Default  |
| --------------- | ------------------------------------- | -------- |
| Writing Style   | Academic, Business, Technical, Casual | Academic |
| Citation Format | APA, MLA, IEEE, BibTeX                | APA      |
| Word Count      | 500–5000                              | 1000     |
| Language        | English, Spanish, German              | English  |
| Deep Research   | On/Off                                | Off      |

## Performance

| Metric             | Shallow Mode  | Deep Mode     |
| ------------------ | ------------- | ------------- |
| Sources fetched    | 5             | 20–30         |
| Avg. response time | ~5–7 min (hosted free tier) | not measured on free tier |
| Cache hit speedup  | 20–40% faster | 30–60% faster |
| Token usage        | ~2K–5K        | ~8K–15K       |

_Shallow timing observed on the hosted Community Cloud app with the default `openrouter/free`
model (full four-phase run, 2,293-word report). Paid models answer faster. Source counts and
cache speedups measured on typical queries with ChromaDB caching enabled._

## Non-Goals

This tool is **not**:

- A fact-verification engine — always verify critical claims
- Real-time streaming — uses section-by-section progress
- A citation authority — check sources before academic submission
- Optimized for legal/medical/financial advice

## Limitations

- **Rate limits**: Tavily free tier has daily limits
- **Model availability**: OpenRouter free models may be rate-limited, and free reasoning models can consume the output budget on reasoning tokens and return empty content — the pipeline retries once at a higher cap before falling back (mitigated by the fallback chain, not eliminated)
- **Citation accuracy**: Auto-generated citations should be manually verified; inline `[n]` references are checked against the evidence table, but underlying source quality is not judged
- **Language support**: Best results in English; ES/DE are functional but less tested

## Testing

The test suite (481 offline tests — all LLM and Tavily calls are mocked; the full suite runs without API keys) covers evidence extraction, citation validation and bibliography numbering, section-level draft retry, reranking, prompt-injection sanitization, log redaction, token budgets, output-token caps, model fallback, timeouts, and the evaluation harness — including the PR CI job that replays the gold set and posts the delta table.

The injection defence is tested end to end rather than at the regex level:
`tests/test_poisoned_page.py` feeds a poisoned page (real prose plus instruction-shaped text) through
fetch → evidence → draft → judge with a stub model that **obeys** the payload, and asserts what comes
out the other side. Two results worth stating plainly: a citation number the page invents (`[7]`
against a three-source table) is dropped and never reaches the bibliography, but the same page ranked
**first** by the real cross-encoder acquires a legitimate `[1]` and nothing in the drafting path
objects — position in a reference list is not a trust signal. That second finding is documented as a
limitation in [SECURITY.md](SECURITY.md), not quietly dropped.

```bash
pytest tests/ -v
```

## Project Structure

```
├── app.py                # Streamlit UI
├── main.py               # LangGraph workflow orchestration
├── research_agent.py     # Tavily search (parallel variants) + vector store integration
├── evidence_extractor.py # LLM-assisted distillation of sources into an evidence table
├── draft_agent.py        # LLM prompting, section generation, retries, fallback chain, cost controls
├── vector_store.py       # ChromaDB with cross-encoder reranking and TTL
├── sanitize.py           # Prompt-injection neutralization for fetched web content
├── log_redaction.py      # API key redaction from logs and session state
├── cost_estimator.py     # Token/cost estimation with uncertainty
├── citation_formatter.py # APA/MLA/IEEE/BibTeX generation with citation grounding
├── eval/                 # Benchmark harness: gold set, three-tier citation scoring, metrics
├── scripts/              # CI helpers, incl. the replay-eval PR comment
└── tests/                # Pytest suite: 481 tests, all offline (LLM/Tavily mocked)
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-idea`)
3. Run tests (`pytest tests/ -v`)
4. Submit a pull request

See [CONTRIBUTING.md](CONTRIBUTING.md) for detailed guidelines,
[ROADMAP.md](ROADMAP.md) for what is planned and why,
[CHANGELOG.md](CHANGELOG.md) for what shipped, and
[SECURITY.md](SECURITY.md) for the threat model — including which of the protections here
are heuristics rather than guarantees.

## License

MIT License — use freely for personal or commercial projects.

---

**Questions?** [Open an issue](https://github.com/saksham-jain177/agentic-deep-research/issues).
