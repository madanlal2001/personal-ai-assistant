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

Dropped tool calls: Ollama sometimes returns an empty answer (no text, no
tool call) although the model wrote a valid <tool_call> block: its tool
parser loses it (seen with qwen2.5:7b and Ollama 0.32 on requests like "how
much free space is left on my computer?": 19 tokens generated, nothing
returned; the same prompt rendered by hand gave a correct tool call). When
that happens, the request is sent once more without Ollama's tool parsing:
the tool list goes into the system message in the same format the model
was trained on, and the <tool_call> block is read from the text here.

Images (screen helper): a Message's `images` (base64) go into the Ollama
message as "images"; only models whose /api/show capabilities include
"vision" can read them (see capabilities()). `keep_alive` is a top-level
request field in Ollama, not a model option, so it is passed separately:
the vision model is loaded only for a short time so it doesn't keep the
text model out of the GPU.
"""

from __future__ import annotations

import json
import re
import time
import uuid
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
        keep_alive = kwargs.pop("keep_alive", None)
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": [self._to_ollama_message(m) for m in messages],
            "stream": False,
        }
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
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
            detail = self._error_detail(getattr(exc, "response", None))
            raise ModelProviderError(f"Ollama chat request failed: {exc}{detail}") from exc
        elapsed = time.monotonic() - start

        data = resp.json()
        message = data.get("message", {})
        content = message.get("content", "") or ""
        tool_calls = self._parse_tool_calls(message.get("tool_calls") or [])

        if tools and not tool_calls and not content.strip() and data.get("eval_count"):
            # The model wrote something but Ollama returned nothing: see the
            # module docstring. Ask again and read the tool call ourselves.
            retry = self._chat_with_tools_in_prompt(payload)
            if retry is not None:
                data = retry
                content, tool_calls = self._read_text_tool_calls(data.get("message", {}).get("content", "") or "",
                                                                 {t.name for t in tools})

        return ModelResponse(
            content=content,
            model=target_model,
            tool_calls=tool_calls,
            raw=data,
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
            latency_seconds=elapsed,
        )

    def _chat_with_tools_in_prompt(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        tools_text = "\n".join(json.dumps(t, ensure_ascii=False) for t in payload["tools"])
        instructions = (
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            f"<tools>\n{tools_text}\n</tools>\n\n"
            "For each function call, return a json object with function name and arguments within "
            "<tool_call></tool_call> XML tags:\n<tool_call>\n"
            '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
        )
        messages = [dict(m) for m in payload["messages"]]
        if messages and messages[0]["role"] == "system":
            messages[0]["content"] = messages[0]["content"] + "\n\n" + instructions
        else:
            messages.insert(0, {"role": "system", "content": instructions})
        retry = {k: v for k, v in payload.items() if k != "tools"}
        retry["messages"] = messages
        try:
            resp = requests.post(f"{self._host}/api/chat", json=retry, timeout=self._timeout)
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError):
            return None

    @staticmethod
    def _read_text_tool_calls(text: str, tool_names: set[str]) -> tuple[str, list[ToolCall]]:
        """Tool calls written as <tool_call>{...}</tool_call> in the text.
        Only tools that were offered count. Returns (remaining text, calls)."""
        calls = []
        for block in re.findall(r"<tool_call>\s*(\{.*?\})\s*(?:</tool_call>|$)", text, re.DOTALL):
            try:
                data = json.loads(block)
            except ValueError:
                continue
            arguments = data.get("arguments") or {}
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    continue
            if data.get("name") in tool_names and isinstance(arguments, dict):
                calls.append(ToolCall(id=f"call_{uuid.uuid4().hex[:8]}", name=data["name"], arguments=arguments))
        # Never show the raw block, even for a tool that wasn't offered.
        text = re.sub(r"<tool_call>.*?(</tool_call>|$)", "", text, flags=re.DOTALL).strip()
        return text, calls

    @staticmethod
    def _to_ollama_message(message: Message) -> dict[str, Any]:
        out: dict[str, Any] = {"role": message.role.value, "content": message.content}
        if message.tool_calls:
            out["tool_calls"] = [
                {"function": {"name": tc.name, "arguments": tc.arguments}} for tc in message.tool_calls
            ]
        if message.images:
            out["images"] = list(message.images)
        return out

    @staticmethod
    def _error_detail(resp: Any) -> str:
        """Ollama's own reason ("model ... not found") is in the JSON body,
        which raise_for_status() leaves out of the exception text."""
        if resp is None:
            return ""
        try:
            error = resp.json().get("error")
        except Exception:  # not JSON, or no body
            return ""
        return f" ({str(error)[:200]})" if error else ""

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

    def capabilities(self, model: str | None = None) -> set[str]:
        """What a model can do, from Ollama's /api/show: e.g. {"completion",
        "tools"} for qwen2.5, plus "vision" for models that read images.
        Raises ModelProviderError if the model isn't there or Ollama can't
        be reached."""
        target = model or self._default_model
        try:
            resp = requests.post(f"{self._host}/api/show", json={"model": target}, timeout=10)
            resp.raise_for_status()
        except requests.RequestException as exc:
            detail = self._error_detail(getattr(exc, "response", None))
            raise ModelProviderError(f"Could not read model {target!r}: {exc}{detail}") from exc
        try:
            return {str(c) for c in resp.json().get("capabilities") or []}
        except (ValueError, AttributeError) as exc:
            raise ModelProviderError(f"Unexpected /api/show reply for {target!r}") from exc

    def running_models(self) -> list[dict[str, Any]]:
        """Loaded models from /api/ps: name, size and size_vram in bytes.
        size_vram < size means part of the model runs on the CPU."""
        try:
            resp = requests.get(f"{self._host}/api/ps", timeout=5)
            resp.raise_for_status()
            models = resp.json().get("models") or []
        except (requests.RequestException, ValueError, AttributeError) as exc:
            raise ModelProviderError(f"Failed to list loaded models: {exc}") from exc
        return [{"name": m.get("name"), "size": m.get("size", 0), "size_vram": m.get("size_vram", 0)}
                for m in models if isinstance(m, dict)]

    def unload(self, model: str) -> None:
        """Free a model's memory now (Ollama: keep_alive 0)."""
        self._generate_no_prompt({"model": model, "keep_alive": 0})

    def preload(self, model: str | None = None) -> None:
        """Load a model without asking it anything, so the next question is fast."""
        self._generate_no_prompt({"model": model or self._default_model})

    def _generate_no_prompt(self, body: dict[str, Any]) -> None:
        try:
            resp = requests.post(f"{self._host}/api/generate", json=body, timeout=self._timeout)
            resp.raise_for_status()
        except requests.RequestException as exc:
            detail = self._error_detail(getattr(exc, "response", None))
            raise ModelProviderError(f"Ollama load/unload failed: {exc}{detail}") from exc

    def list_models(self) -> list[str]:
        try:
            resp = requests.get(f"{self._host}/api/tags", timeout=5)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise ModelProviderError(f"Failed to list Ollama models: {exc}") from exc

        data = resp.json()
        return [m["name"] for m in data.get("models", [])]
