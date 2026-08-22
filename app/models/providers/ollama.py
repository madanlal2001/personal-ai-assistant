"""
OllamaProvider: LLMProvider implementation backed by a local Ollama server.

Talks to Ollama's HTTP API (/api/chat, /api/tags, /api/version). No cloud
calls, no API keys. Nothing outside this module (and the CLI wiring that
constructs it) should import Ollama-specific details -- the rest of the
system depends on app.core.interfaces.LLMProvider only.

Tool-call format was verified directly against a running Ollama server
with qwen2.5:3b-instruct (not assumed from docs). When a request includes
`tools`, Ollama returns:

    {"message": {"role": "assistant", "content": "",
                  "tool_calls": [{"id": "...", "function":
                      {"name": "...", "arguments": {...}}}]}}

with `arguments` already parsed as a JSON object (not a string to
re-parse). A tool result is sent back as a plain {"role": "tool",
"content": "..."} message -- Ollama does not require echoing a
tool_call_id. All of this parsing/formatting stays local to this file;
the rest of the system only ever sees ToolCall/ToolSpec.
"""

from __future__ import annotations

import time
from typing import Any

import requests

from app.core.interfaces import LLMProvider, Message, ModelResponse, ToolCall, ToolSpec
from app.models.base import ModelProviderError


class OllamaProvider(LLMProvider):
    def __init__(self, host: str, default_model: str, timeout_seconds: float = 120.0):
        self._host = host.rstrip("/")
        self._default_model = default_model
        self._timeout = timeout_seconds

    def chat(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        tools: list[ToolSpec] | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        target_model = model or self._default_model
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": [self._to_ollama_message(m) for m in messages],
            "stream": False,
        }
        if tools:
            payload["tools"] = [self._to_ollama_tool(t) for t in tools]

        options = {k: v for k, v in kwargs.items() if v is not None}
        if options:
            payload["options"] = options

        start = time.monotonic()
        try:
            resp = requests.post(f"{self._host}/api/chat", json=payload, timeout=self._timeout)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise ModelProviderError(f"Ollama chat request failed: {exc}") from exc
        elapsed = time.monotonic() - start

        data = resp.json()
        message = data.get("message", {})
        content = message.get("content", "") or ""
        tool_calls = self._parse_tool_calls(message.get("tool_calls") or [])

        return ModelResponse(
            content=content,
            model=target_model,
            tool_calls=tool_calls,
            raw=data,
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
            latency_seconds=elapsed,
        )

    @staticmethod
    def _to_ollama_message(message: Message) -> dict[str, Any]:
        out: dict[str, Any] = {"role": message.role.value, "content": message.content}
        if message.tool_calls:
            out["tool_calls"] = [
                {"function": {"name": tc.name, "arguments": tc.arguments}} for tc in message.tool_calls
            ]
        return out

    @staticmethod
    def _to_ollama_tool(spec: ToolSpec) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            },
        }

    @staticmethod
    def _parse_tool_calls(raw_tool_calls: list[dict[str, Any]]) -> list[ToolCall]:
        parsed: list[ToolCall] = []
        for raw in raw_tool_calls:
            function = raw.get("function", {})
            name = function.get("name")
            if not name:
                continue
            parsed.append(
                ToolCall(id=raw.get("id"), name=name, arguments=function.get("arguments") or {})
            )
        return parsed

    def is_available(self) -> bool:
        try:
            resp = requests.get(f"{self._host}/api/version", timeout=5)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def list_models(self) -> list[str]:
        try:
            resp = requests.get(f"{self._host}/api/tags", timeout=5)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise ModelProviderError(f"Failed to list Ollama models: {exc}") from exc

        data = resp.json()
        return [m["name"] for m in data.get("models", [])]
