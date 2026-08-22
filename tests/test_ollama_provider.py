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
