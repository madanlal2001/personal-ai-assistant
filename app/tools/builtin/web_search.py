"""
WebSearchTool: zero-cost web search, behind a replaceable WebSearchProvider
interface.

EXPERIMENTAL / LIMITED COVERAGE -- read before relying on this:

The only implementation here, FreeWebSearchProvider, uses DuckDuckGo's
public, key-less Instant Answer API (https://api.duckduckgo.com/). This
was chosen after evaluating the zero-cost options and rejecting the
alternatives:
  - Paid APIs (Google CSE, Tavily, Serper, Bing) are out of scope for a
    zero-cost V1 by project constraint.
  - HTML scraping of a search engine's results page is fragile, breaks
    without notice, and sits in a ToS gray area -- rejected on
    reliability grounds, not just principle.
  - Public SearxNG instances are free and key-less, but depend on
    third-party infrastructure with unpredictable uptime -- a bigger
    reliability risk than an official documented endpoint.

Verified directly against the live endpoint before implementing (not
assumed from documentation): it reliably returns a useful abstract for
well-known encyclopedic topics ("Python programming language" -> a full
Wikipedia abstract), but returned a **completely empty result** for
"current president of France" and "best local LLM for CPU inference
2026" -- it is an instant-answer box, not a general web search index.
Treat this provider as experimental: fine for "what is X" questions
about well-known topics, unreliable for "what just happened" questions.
WebSearchTool reports zero results honestly rather than fabricating one.

WebSearchProvider is the swap point for a future paid provider
(TavilyProvider, SerperProvider, ...) -- WebSearchTool depends only on
the interface.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import requests

from app.tools.base import Tool, ToolResult

DEFAULT_MAX_RESULTS = 5
HARD_MAX_RESULTS = 10  # cap regardless of what the caller asks for
REQUEST_TIMEOUT_SECONDS = 10
MAX_SNIPPET_CHARS = 500


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str


class WebSearchProviderError(Exception):
    """Raised when a provider cannot fulfill a search request."""


class WebSearchProvider(ABC):
    @abstractmethod
    def search(self, query: str, max_results: int) -> list[SearchResult]:
        raise NotImplementedError

    @abstractmethod
    def is_available(self) -> bool:
        raise NotImplementedError


class FreeWebSearchProvider(WebSearchProvider):
    """DuckDuckGo Instant Answer API. See module docstring for the
    reliability evaluation behind this choice -- intentionally labeled
    experimental, not production-grade general web search."""

    def __init__(self, timeout_seconds: float = REQUEST_TIMEOUT_SECONDS) -> None:
        self._timeout = timeout_seconds
        self._endpoint = "https://api.duckduckgo.com/"

    def search(self, query: str, max_results: int) -> list[SearchResult]:
        params = {"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"}
        try:
            resp = requests.get(self._endpoint, params=params, timeout=self._timeout)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise WebSearchProviderError(f"web search request failed: {exc}") from exc

        try:
            data = resp.json()
        except ValueError as exc:
            raise WebSearchProviderError(f"web search returned a non-JSON response: {exc}") from exc

        return self._parse_results(data, max_results)

    def is_available(self) -> bool:
        try:
            resp = requests.get(self._endpoint, params={"q": "test", "format": "json"}, timeout=5)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    @staticmethod
    def _parse_results(data: dict[str, Any], max_results: int) -> list[SearchResult]:
        results: list[SearchResult] = []

        abstract_text = data.get("AbstractText") or data.get("Abstract")
        if abstract_text:
            results.append(
                SearchResult(
                    title=data.get("Heading") or "Instant answer",
                    url=data.get("AbstractURL", ""),
                    snippet=abstract_text[:MAX_SNIPPET_CHARS],
                )
            )

        for topic in data.get("RelatedTopics", []):
            if len(results) >= max_results:
                break
            if not isinstance(topic, dict):
                continue
            # Category groupings nest their own entries under "Topics";
            # plain entries have "Text"/"FirstURL" directly.
            entries = topic.get("Topics") or [topic]
            for entry in entries:
                if len(results) >= max_results:
                    break
                if not isinstance(entry, dict):
                    continue
                text = entry.get("Text")
                url = entry.get("FirstURL")
                if not text or not url:
                    continue
                title = text.split(" - ", 1)[0]
                results.append(SearchResult(title=title, url=url, snippet=text[:MAX_SNIPPET_CHARS]))

        return results[:max_results]


class WebSearchTool(Tool):
    def __init__(self, provider: WebSearchProvider | None = None) -> None:
        self._provider = provider or FreeWebSearchProvider()

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return (
            "Search the web for information that may not be in your training "
            "data or may have changed since. EXPERIMENTAL: backed by a free, "
            "key-less instant-answer API, not a full search index -- it "
            "reliably covers well-known encyclopedic topics but often returns "
            "zero results for current events, news, or obscure queries. If it "
            "returns no results, say so honestly rather than guessing."
        )

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query."},
                "max_results": {
                    "type": "integer",
                    "description": f"Maximum results to return (default {DEFAULT_MAX_RESULTS}, hard cap {HARD_MAX_RESULTS}).",
                },
            },
            "required": ["query"],
        }

    def execute(self, arguments: dict[str, Any]) -> ToolResult:
        query = (arguments.get("query") or "").strip()
        if not query:
            return ToolResult(success=False, error="query must not be empty")

        max_results = arguments.get("max_results", DEFAULT_MAX_RESULTS)
        if not isinstance(max_results, int) or max_results <= 0:
            max_results = DEFAULT_MAX_RESULTS
        max_results = min(max_results, HARD_MAX_RESULTS)

        start = time.monotonic()
        try:
            results = self._provider.search(query, max_results)
        except WebSearchProviderError as exc:
            return ToolResult(success=False, error=str(exc), metadata={"query": query})

        elapsed = time.monotonic() - start
        metadata = {
            "query": query,
            "result_count": len(results),
            "provider": type(self._provider).__name__,
            "execution_seconds": round(elapsed, 4),
        }

        if not results:
            return ToolResult(
                success=True,
                output=(
                    "No results found via the free instant-answer search provider for this query. "
                    "This zero-cost provider only reliably covers well-known encyclopedic topics, "
                    "not current events or long-tail queries -- treat this as 'no information found', "
                    "not as evidence nothing exists."
                ),
                metadata=metadata,
            )

        lines = [f"{i}. {r.title} ({r.url})\n   {r.snippet}" for i, r in enumerate(results, start=1)]
        return ToolResult(success=True, output="\n".join(lines), metadata=metadata)
