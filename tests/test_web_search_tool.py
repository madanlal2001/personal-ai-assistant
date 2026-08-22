import requests

from app.tools.builtin.web_search import (
    FreeWebSearchProvider,
    SearchResult,
    WebSearchProvider,
    WebSearchProviderError,
    WebSearchTool,
)


class FakeSearchProvider(WebSearchProvider):
    def __init__(self, results=None, raises: Exception | None = None):
        self._results = results or []
        self._raises = raises
        self.last_query = None
        self.last_max_results = None

    def search(self, query, max_results):
        self.last_query = query
        self.last_max_results = max_results
        if self._raises is not None:
            raise self._raises
        return self._results

    def is_available(self):
        return True


class FakeResponse:
    def __init__(self, json_data, status_code=200):
        self._json_data = json_data
        self.status_code = status_code

    def json(self):
        return self._json_data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"status {self.status_code}")


# -- WebSearchTool: tool layer, using a fake provider ---------------------


def test_valid_query_with_results():
    provider = FakeSearchProvider(
        results=[SearchResult(title="Python", url="https://example.com/python", snippet="A language.")]
    )
    tool = WebSearchTool(provider=provider)

    result = tool.execute({"query": "python programming language"})

    assert result.success is True
    assert "Python" in result.output
    assert "https://example.com/python" in result.output
    assert result.metadata["result_count"] == 1
    assert provider.last_query == "python programming language"


def test_empty_query_rejected():
    tool = WebSearchTool(provider=FakeSearchProvider())
    result = tool.execute({"query": "  "})
    assert result.success is False
    assert "empty" in result.error


def test_provider_failure_returns_structured_error():
    provider = FakeSearchProvider(raises=WebSearchProviderError("network unreachable"))
    tool = WebSearchTool(provider=provider)

    result = tool.execute({"query": "anything"})

    assert result.success is False
    assert "network unreachable" in result.error


def test_zero_results_is_success_with_honest_message():
    tool = WebSearchTool(provider=FakeSearchProvider(results=[]))

    result = tool.execute({"query": "extremely obscure long tail query"})

    assert result.success is True
    assert "No results found" in result.output
    assert result.metadata["result_count"] == 0


def test_max_results_is_capped():
    provider = FakeSearchProvider(results=[])
    tool = WebSearchTool(provider=provider)

    tool.execute({"query": "test", "max_results": 999})

    assert provider.last_max_results == 10  # HARD_MAX_RESULTS


# -- FreeWebSearchProvider: real parsing logic, mocked HTTP ---------------


def test_free_provider_parses_abstract(monkeypatch):
    monkeypatch.setattr(
        "app.tools.builtin.web_search.requests.get",
        lambda url, params, timeout: FakeResponse(
            {
                "Heading": "Python (programming language)",
                "AbstractText": "Python is a high-level programming language.",
                "AbstractURL": "https://en.wikipedia.org/wiki/Python",
                "RelatedTopics": [],
            }
        ),
    )
    provider = FreeWebSearchProvider()

    results = provider.search("python programming language", max_results=5)

    assert len(results) == 1
    assert results[0].title == "Python (programming language)"
    assert results[0].url == "https://en.wikipedia.org/wiki/Python"


def test_free_provider_returns_empty_for_no_abstract_or_topics(monkeypatch):
    monkeypatch.setattr(
        "app.tools.builtin.web_search.requests.get",
        lambda url, params, timeout: FakeResponse(
            {"AbstractText": "", "RelatedTopics": []}
        ),
    )
    provider = FreeWebSearchProvider()

    results = provider.search("current president of some country", max_results=5)

    assert results == []


def test_free_provider_parses_related_topics(monkeypatch):
    monkeypatch.setattr(
        "app.tools.builtin.web_search.requests.get",
        lambda url, params, timeout: FakeResponse(
            {
                "AbstractText": "",
                "RelatedTopics": [
                    {"Text": "Topic One - a description", "FirstURL": "https://example.com/one"},
                    {"Text": "Topic Two - another description", "FirstURL": "https://example.com/two"},
                ],
            }
        ),
    )
    provider = FreeWebSearchProvider()

    results = provider.search("some query", max_results=5)

    assert len(results) == 2
    assert results[0].title == "Topic One"


def test_free_provider_request_failure_raises_provider_error(monkeypatch):
    def fake_get(url, params, timeout):
        raise requests.ConnectionError("no network")

    monkeypatch.setattr("app.tools.builtin.web_search.requests.get", fake_get)
    provider = FreeWebSearchProvider()

    try:
        provider.search("anything", max_results=5)
        assert False, "expected WebSearchProviderError"
    except WebSearchProviderError as exc:
        assert "no network" in str(exc)


def test_free_provider_malformed_json_response_raises_provider_error(monkeypatch):
    class BadJsonResponse:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            raise ValueError("not json")

    monkeypatch.setattr(
        "app.tools.builtin.web_search.requests.get",
        lambda url, params, timeout: BadJsonResponse(),
    )
    provider = FreeWebSearchProvider()

    try:
        provider.search("anything", max_results=5)
        assert False, "expected WebSearchProviderError"
    except WebSearchProviderError as exc:
        assert "non-JSON" in str(exc)
