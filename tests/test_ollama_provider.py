import requests
import pytest

from app.core.interfaces import Message, Role
from app.models.base import ModelProviderError
from app.models.providers.ollama import OllamaProvider


class FakeResponse:
    def __init__(self, json_data, status_code=200):
        self._json_data = json_data
        self.status_code = status_code

    def json(self):
        return self._json_data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"status {self.status_code}")


def test_chat_returns_model_response(monkeypatch):
    def fake_post(url, json, timeout):
        assert url.endswith("/api/chat")
        assert json["model"] == "qwen2.5:3b-instruct"
        assert json["messages"] == [{"role": "user", "content": "hi"}]
        return FakeResponse(
            {
                "message": {"role": "assistant", "content": "hello there"},
                "prompt_eval_count": 10,
                "eval_count": 5,
            }
        )

    monkeypatch.setattr("app.models.providers.ollama.requests.post", fake_post)

    provider = OllamaProvider(host="http://127.0.0.1:11434", default_model="qwen2.5:3b-instruct")
    response = provider.chat([Message(role=Role.USER, content="hi")])

    assert response.content == "hello there"
    assert response.model == "qwen2.5:3b-instruct"
    assert response.prompt_tokens == 10
    assert response.completion_tokens == 5
    assert response.latency_seconds is not None


def test_chat_raises_model_provider_error_on_request_exception(monkeypatch):
    def fake_post(url, json, timeout):
        raise requests.ConnectionError("boom")

    monkeypatch.setattr("app.models.providers.ollama.requests.post", fake_post)
    provider = OllamaProvider(host="http://127.0.0.1:11434", default_model="m")

    with pytest.raises(ModelProviderError):
        provider.chat([Message(role=Role.USER, content="hi")])


def test_is_available_true(monkeypatch):
    monkeypatch.setattr(
        "app.models.providers.ollama.requests.get",
        lambda url, timeout: FakeResponse({}, 200),
    )
    provider = OllamaProvider(host="http://127.0.0.1:11434", default_model="m")
    assert provider.is_available() is True


def test_is_available_false_on_connection_error(monkeypatch):
    def fake_get(url, timeout):
        raise requests.ConnectionError("no server")

    monkeypatch.setattr("app.models.providers.ollama.requests.get", fake_get)
    provider = OllamaProvider(host="http://127.0.0.1:11434", default_model="m")
    assert provider.is_available() is False


def test_list_models(monkeypatch):
    monkeypatch.setattr(
        "app.models.providers.ollama.requests.get",
        lambda url, timeout: FakeResponse({"models": [{"name": "qwen2.5:3b-instruct"}]}, 200),
    )
    provider = OllamaProvider(host="http://127.0.0.1:11434", default_model="m")
    assert provider.list_models() == ["qwen2.5:3b-instruct"]


def test_list_models_raises_on_error(monkeypatch):
    def fake_get(url, timeout):
        raise requests.ConnectionError("no server")

    monkeypatch.setattr("app.models.providers.ollama.requests.get", fake_get)
    provider = OllamaProvider(host="http://127.0.0.1:11434", default_model="m")

    with pytest.raises(ModelProviderError):
        provider.list_models()


# -- a tool call dropped by Ollama is recovered ---------------------------------------

from app.core.interfaces import ToolSpec  # noqa: E402

SPEC = ToolSpec(name="laptop", description="Control the computer.",
                parameters={"type": "object", "properties": {"action": {"type": "string"}}})


def _provider_with_replies(monkeypatch, replies):
    sent = []

    def fake_post(url, json, timeout):
        sent.append(json)
        return FakeResponse(replies[len(sent) - 1])

    monkeypatch.setattr("app.models.providers.ollama.requests.post", fake_post)
    return OllamaProvider(host="http://h", default_model="m"), sent


def test_dropped_tool_call_is_read_from_a_second_try(monkeypatch):
    provider, sent = _provider_with_replies(monkeypatch, [
        {"message": {"role": "assistant", "content": ""}, "eval_count": 19},
        {"message": {"role": "assistant", "content":
                     '<tool_call>\n{"name": "laptop", "arguments": {"action": "system_status"}}\n</tool_call>'}},
    ])
    response = provider.chat([Message(role=Role.SYSTEM, content="Be helpful."),
                              Message(role=Role.USER, content="how much free space?")], tools=[SPEC])
    assert [(c.name, c.arguments) for c in response.tool_calls] == [("laptop", {"action": "system_status"})]
    assert response.content == ""
    retry = sent[1]
    assert "tools" not in retry  # Ollama's parser is skipped the second time
    assert retry["messages"][0]["content"].startswith("Be helpful.\n\n# Tools")
    assert '"name": "laptop"' in retry["messages"][0]["content"]
    assert len(retry["messages"]) == 2


def test_second_try_only_accepts_offered_tools_and_keeps_text(monkeypatch):
    provider, _ = _provider_with_replies(monkeypatch, [
        {"message": {"role": "assistant", "content": ""}, "eval_count": 5},
        {"message": {"role": "assistant", "content":
                     'Sure.<tool_call>{"name": "shell", "arguments": {"cmd": "rm -rf ~"}}</tool_call>'}},
    ])
    response = provider.chat([Message(role=Role.USER, content="hi")], tools=[SPEC])
    assert response.tool_calls == []
    assert response.content == "Sure."


def test_no_second_try_when_nothing_was_generated_or_no_tools(monkeypatch):
    provider, sent = _provider_with_replies(monkeypatch, [
        {"message": {"role": "assistant", "content": ""}, "eval_count": 0},
        {"message": {"role": "assistant", "content": ""}, "eval_count": 9},
    ])
    provider.chat([Message(role=Role.USER, content="hi")], tools=[SPEC])
    provider.chat([Message(role=Role.USER, content="hi")])
    assert len(sent) == 2


# --- Images and keep_alive (screen helper, step 1) ---------------------------

def _capture_posts(monkeypatch, reply=None):
    sent = []

    def fake_post(url, json, timeout):
        sent.append((url, json))
        return FakeResponse(reply or {"message": {"role": "assistant", "content": "ok"}, "eval_count": 1})

    monkeypatch.setattr("app.models.providers.ollama.requests.post", fake_post)
    return sent


def test_images_are_sent_with_their_message_only(monkeypatch):
    sent = _capture_posts(monkeypatch)
    provider = OllamaProvider(host="http://127.0.0.1:11434", default_model="qwen2.5vl:7b")
    provider.chat([
        Message(role=Role.SYSTEM, content="describe"),
        Message(role=Role.USER, content="what is this?", images=["aGVsbG8="]),
    ])
    messages = sent[0][1]["messages"]
    assert messages[0] == {"role": "system", "content": "describe"}
    assert messages[1] == {"role": "user", "content": "what is this?", "images": ["aGVsbG8="]}


def test_messages_without_images_have_no_images_key(monkeypatch):
    sent = _capture_posts(monkeypatch)
    OllamaProvider(host="http://h", default_model="m").chat([Message(role=Role.USER, content="hi")])
    assert "images" not in sent[0][1]["messages"][0]


def test_keep_alive_is_a_top_level_field_not_an_option(monkeypatch):
    sent = _capture_posts(monkeypatch)
    OllamaProvider(host="http://h", default_model="m").chat(
        [Message(role=Role.USER, content="hi")], keep_alive="2m", num_ctx=8192)
    payload = sent[0][1]
    assert payload["keep_alive"] == "2m"
    assert payload["options"] == {"num_ctx": 8192}


def test_no_keep_alive_unless_asked(monkeypatch):
    sent = _capture_posts(monkeypatch)
    OllamaProvider(host="http://h", default_model="m").chat([Message(role=Role.USER, content="hi")])
    assert "keep_alive" not in sent[0][1] and "options" not in sent[0][1]


def test_images_are_not_in_the_returned_raw_data(monkeypatch):
    _capture_posts(monkeypatch)
    response = OllamaProvider(host="http://h", default_model="m").chat(
        [Message(role=Role.USER, content="look", images=["c2VjcmV0"])])
    assert "c2VjcmV0" not in str(response.raw)


class ErrorResponse(FakeResponse):
    """Like requests: the HTTPError carries the response, whose JSON body
    holds Ollama's reason."""

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Client Error", response=self)


def test_ollama_reason_is_kept_in_the_error(monkeypatch):
    monkeypatch.setattr("app.models.providers.ollama.requests.post",
                        lambda url, json, timeout: ErrorResponse({"error": "model 'qwen2.5vl:7b' not found"}, 404))
    with pytest.raises(ModelProviderError, match="not found"):
        OllamaProvider(host="http://h", default_model="m").chat([Message(role=Role.USER, content="hi")])


def test_capabilities_reads_api_show(monkeypatch):
    calls = []

    def fake_post(url, json, timeout):
        calls.append((url, json))
        return FakeResponse({"capabilities": ["completion", "vision"]})

    monkeypatch.setattr("app.models.providers.ollama.requests.post", fake_post)
    provider = OllamaProvider(host="http://h", default_model="text")
    assert provider.capabilities("qwen2.5vl:7b") == {"completion", "vision"}
    assert calls == [("http://h/api/show", {"model": "qwen2.5vl:7b"})]


def test_capabilities_of_a_missing_model_raises_with_reason(monkeypatch):
    monkeypatch.setattr("app.models.providers.ollama.requests.post",
                        lambda url, json, timeout: ErrorResponse({"error": "model 'x' not found"}, 404))
    with pytest.raises(ModelProviderError, match="not found"):
        OllamaProvider(host="http://h", default_model="m").capabilities("x")


def test_capabilities_missing_from_an_old_ollama_means_none(monkeypatch):
    monkeypatch.setattr("app.models.providers.ollama.requests.post",
                        lambda url, json, timeout: FakeResponse({"modelfile": "..."}))
    assert OllamaProvider(host="http://h", default_model="m").capabilities() == set()
