import os
import json
import logging
import hashlib
import math
import re
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from tavily import TavilyClient
from urllib.parse import urlparse
from typing import List, Dict, Any

from sanitize import sanitize_results

# Module logger: propagates to the root logging config set up by draft_agent/
# evidence_extractor/app (research_agent.log). Avoids bare print() status
# output so operational events are timestamped, leveled, and filterable.
logger = logging.getLogger(__name__)

# Load environment variables from .env
load_dotenv()

# Optional: Import vector store if available
VECTOR_STORE_ENABLED = os.getenv("ENABLE_VECTOR_STORE", "false").lower() == "true"
vector_store = None
if VECTOR_STORE_ENABLED:
    try:
        from vector_store import get_vector_store
        vector_store = get_vector_store()
        logger.info("Vector store enabled and initialized")
    except ImportError:
        logger.warning("Vector store dependencies not installed, proceeding without it")
        VECTOR_STORE_ENABLED = False
    except Exception as e:
        logger.warning(f"Vector store initialization failed: {e}, proceeding without it")
        VECTOR_STORE_ENABLED = False

def _is_excluded_domain(url: str, excluded_domains) -> bool:
    """True if url's host IS an excluded domain or a subdomain of one.

    Matches on domain boundaries: "x.com" excludes "x.com" and "www.x.com"
    but NOT "netflix.com" (which a naive endswith("x.com") would exclude).
    """
    domain = urlparse(url).netloc.lower()
    # netloc can carry credentials and a port ("user@x.com:443"); the host is
    # what the exclusion list is written against.
    domain = domain.rsplit("@", 1)[-1].split(":", 1)[0]
    return any(domain == ex or domain.endswith("." + ex) for ex in excluded_domains)

def _merge_unique_sources(
    data: List[Dict[str, Any]],
    url_set: set,
    candidates: List[Dict[str, Any]],
    limit: int | None = None,
) -> int:
    """Append unseen-URL candidates into ``data`` up to ``limit``; return count added."""
    added = 0
    for item in candidates:
        if limit is not None and len(data) >= limit:
            break
        url = item.get("url") or ""
        if url not in url_set:
            data.append(item)
            url_set.add(url)
            added += 1
    return added


def _strip_cache_flags(data):
    """Count from_cache entries, then strip the internal flag from each item.

    Returns the count so the caller can log it after the flag is gone
    (counting after the pop always yielded 0).
    """
    cached_count = len([d for d in data if d.get('from_cache')])
    for item in data:
        item.pop('from_cache', None)
    return cached_count


# These conservative cutoffs were checked against the bad sugar retrieval in
# the persisted Chroma collection: unrelated scores were about -11 / distance
# 2.2, while same-topic sugar sources scored 5.8+ / distance below 0.9.
CACHE_MIN_RERANK_SCORE = 0.0
CACHE_MAX_L2_DISTANCE = 1.0

_QUERY_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "into", "about",
    "latest", "advancements", "advancement", "recent", "breakthroughs",
    "breakthrough", "overview", "developments", "development", "trends",
    "trend", "future", "new", "modern", "current", "guide", "review",
    "what", "how", "why", "when", "where", "exploring", "unveiling",
    "technology", "technologies", "research", "study", "studies", "report",
}


def _core_query_terms(query: str) -> set[str]:
    """Extract distinctive subject terms from a query (excluding generic modifiers)."""
    tokens = re.findall(r"[a-z0-9]+", (query or "").lower())
    return {t for t in tokens if len(t) >= 3 and t not in _QUERY_STOPWORDS}


def _has_query_topic_overlap(query: str, result: dict) -> bool:
    """True when a cached result mentions the query's core subject terms."""
    core_terms = _core_query_terms(query)
    if not core_terms:
        return True
    metadata = result.get("metadata") or {}
    haystack = f"{metadata.get('title', '')} {result.get('content', '')}".lower()
    haystack_tokens = set(re.findall(r"[a-z0-9]+", haystack))
    matches = len(core_terms & haystack_tokens)
    required = 1 if len(core_terms) <= 2 else (len(core_terms) + 1) // 2
    return matches >= required


def _filter_relevant_cache_results(results, query: str = ""):
    """Keep only source documents with a credible query match.

    Cross-encoder scores are preferred. If reranking is disabled or failed,
    the vector-store L2 distance is used as a conservative fallback. When
    ``query`` is provided, also require core subject-term overlap so generic
    phrase matches (e.g. "latest advancements") cannot leak off-topic docs.
    """
    accepted = []
    for result in results or []:
        if not isinstance(result, dict):
            continue
        metadata = result.get("metadata") or {}
        if metadata.get("type") != "source":
            continue
        content = str(result.get("content") or "").strip()
        url = str(metadata.get("url") or "").strip()
        if not content or not url or url.startswith("cache://"):
            continue
        if query and not _has_query_topic_overlap(query, result):
            continue

        score = result.get("rerank_score")
        if score is not None:
            try:
                score = float(score)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(score) or score < CACHE_MIN_RERANK_SCORE:
                continue
        else:
            raw_distance = result.get("distance")
            if raw_distance is None:
                continue
            try:
                distance = float(raw_distance)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(distance) or distance > CACHE_MAX_L2_DISTANCE:
                continue
        accepted.append(result)
    return accepted


def research_web(query, deep_research=False, language='en'):
    """Fetch fresh web research, using only high-confidence cached sources."""
    try:
        PREFER_CACHE = os.getenv("PREFER_CACHE_RESULTS", "false").lower() == "true"
        query_id = hashlib.sha256((query or "").strip().encode("utf-8")).hexdigest()[:12]
        cache_target = 10 if deep_research else 5
        logger.info(
            "Research retrieval started query_id=%s deep_research=%s language=%s",
            query_id, deep_research, language,
        )

        # Cache reuse is restricted to real source documents and gated by the
        # reranker (or a conservative vector-distance fallback). Prior AI
        # summaries are never valid research sources.
        vector_results = []
        if VECTOR_STORE_ENABLED and vector_store:
            try:
                candidates = vector_store.search(
                    query=query,
                    language=language,
                    top_k=cache_target,
                    source_only=True,
                )
                vector_results = _filter_relevant_cache_results(candidates, query=query)
                scores = [
                    round(float(item["rerank_score"]), 3)
                    if item.get("rerank_score") is not None
                    else round(float(item["distance"]), 3)
                    for item in vector_results
                ]
                titles = [item["metadata"].get("title", "")[:100] for item in vector_results]
                logger.info(
                    "Vector cache query_id=%s candidates=%d accepted=%d scores=%s titles=%s",
                    query_id, len(candidates), len(vector_results), scores, titles,
                )

                # A result count is meaningful only after relevance filtering.
                if PREFER_CACHE and len(vector_results) >= cache_target:
                    logger.info(
                        "Using relevant cached sources only query_id=%s accepted=%d",
                        query_id, len(vector_results),
                    )
                    return sanitize_results([
                        {
                            "title": r["metadata"].get("title", "Cached Result"),
                            "content": r["content"],
                            "url": r["metadata"]["url"],
                        }
                        for r in vector_results
                    ])
            except Exception as e:
                logger.warning(
                    "Vector search failed query_id=%s: %s; continuing with web search",
                    query_id, e,
                )

        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            # If we have vector results, return those; otherwise return error
            if vector_results:
                return sanitize_results([
                    {
                        "title": r['metadata'].get('title', 'Cached Result'),
                        "content": r['content'],
                        "url": r['metadata'].get('url', 'cache://local')
                    }
                    for r in vector_results
                ])
            return [{
                "error": "Missing TAVILY_API_KEY",
                "message": "Set TAVILY_API_KEY in your environment or .env file to enable web research.",
            }]

        tavily_client = TavilyClient(api_key=api_key)
        # Reliability: explicit per-request timeout instead of library default
        search_timeout = float(os.getenv("RESEARCH_TIMEOUT_SECONDS", "60"))
        # Domain filtering (avoid social chatter like reddit by default)
        excluded_env = os.getenv("EXCLUDE_DOMAINS", "reddit.com,x.com,twitter.com,tiktok.com,pinterest.com,instagram.com")
        EXCLUDED_DOMAINS = {d.strip().lower() for d in excluded_env.split(',') if d.strip()}
        # Adjust max_results based on deep_research mode and vector results
        # If we have vector results, fetch fewer new results
        max_results = (20 if deep_research else 5) if vector_results else (30 if deep_research else 5)
        data = []
        url_set = set()
        
        # Add vector results first (they're most relevant)
        for vr in vector_results:
            url = vr['metadata'].get('url', 'cache://local')
            if url not in url_set and not url.startswith('cache://'):
                data.append({
                    "title": vr['metadata'].get('title', 'Cached Result'),
                    "content": vr['content'],
                    "url": url,
                    "from_cache": True
                })
                url_set.add(url)

        # Initial query (reduced for speed)
        results = tavily_client.search(query, max_results=max_results, timeout=search_timeout)
        initial_data = []
        for r in results["results"]:
            u = r.get("url") or ""
            if _is_excluded_domain(u, EXCLUDED_DOMAINS):
                continue
            initial_data.append({"title": r.get("title",""), "content": r.get("content",""), "url": u})
        _merge_unique_sources(data, url_set, initial_data)

        # If deep research mode and fewer than 10 results, try additional queries
        if deep_research and len(data) < 10:
            logger.info(f"Initial query returned {len(data)} results, attempting additional queries")
            # List of variant queries to broaden the search
            variant_queries = [
                f"{query} overview OR review OR advancements",
                f"{query} recent developments OR breakthroughs",
            ]

            def _search_variant(variant_query):
                """Run one variant Tavily search and return filtered results."""
                try:
                    res = tavily_client.search(variant_query, max_results=max_results, timeout=search_timeout)
                except Exception as e:
                    logger.warning(f"Variant query failed: {e}, skipping")
                    return []
                additional_data = []
                for r in res["results"]:
                    u = r.get("url") or ""
                    if _is_excluded_domain(u, EXCLUDED_DOMAINS):
                        continue
                    additional_data.append({"title": r.get("title",""), "content": r.get("content",""), "url": u})
                return additional_data

            # Run the variant sub-queries in parallel (results merged in the
            # original variant order so behavior stays deterministic).
            with ThreadPoolExecutor(max_workers=len(variant_queries)) as executor:
                for additional_data in executor.map(_search_variant, variant_queries):
                    if len(data) >= 15:
                        break
                    added = _merge_unique_sources(data, url_set, additional_data, limit=20)
                    if added == 0:
                        logger.info(
                            "No-progress breaker: variant query added 0 new sources query_id=%s",
                            query_id,
                        )
                        break

        # Rerank fresh (non-cached) results against the query with the local
        # cross-encoder and keep the top-K most relevant. Cached results are
        # already reranked by the vector store, so they stay at the front.
        try:
            from vector_store import rerank_documents
            cached = [d for d in data if d.get('from_cache', False)]
            fresh = [d for d in data if not d.get('from_cache', False)]
            if len(fresh) > 1:
                top_k = int(os.getenv("RERANK_TOP_K", "10"))
                ranked = rerank_documents(query, fresh, top_k=top_k)
                logger.info(f"Reranked {len(fresh)} fresh results, kept top {len(ranked)}")
                data = cached + ranked
        except ImportError:
            pass  # vector store dependencies not installed; keep original order
        except Exception as e:
            logger.warning(f"Reranking failed: {e}, keeping original order")

        # Store results in vector store if enabled
        if VECTOR_STORE_ENABLED and vector_store and data:
            try:
                # Only store non-cached results
                new_sources = [d for d in data if not d.get('from_cache', False)]
                if new_sources:
                    added = vector_store.add_research_data(
                        query=query,
                        sources=new_sources,
                        language=language
                    )
                    logger.info(f"Added {added} new items to vector store")
            except Exception as e:
                logger.error(f"Failed to store in vector DB: {e}")
        
        # Count cache hits and strip the internal flag before returning.
        cached_count = _strip_cache_flags(data)

        # Untrusted web content: neutralize instruction-like patterns before
        # the results are stored in the vector store or reach any LLM prompt.
        data = sanitize_results(data)

        # Optional debug dump (off by default; enable with DEBUG_DUMP_RESEARCH=true)
        if os.getenv("DEBUG_DUMP_RESEARCH", "false").lower() == "true":
            with open("research_data.json", "w") as f:
                json.dump(data, f, indent=2)
        logger.info(
            "Fetched %d research items (%d from cache) query_id=%s",
            len(data), cached_count, query_id,
        )
        return data
    except Exception as e:
        raise Exception(f"Research failed: {str(e)}")
