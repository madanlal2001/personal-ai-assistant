"""
Core abstract interfaces for the agent system.

The Agent Core is meant to depend only on these interfaces, never on
concrete implementations (Ollama, FAISS, SQLite, specific tools, etc.).
That is what lets any of those pieces be swapped out later without
touching agent logic.

Phase 1 defined LLMProvider only. Phase 2 adds the provider-neutral
tool-call representation (ToolCall, ToolSpec) so the Agent can request
tool execution without ever parsing a specific provider's JSON shape.
The Tool interface itself (with .execute()) lives in app.tools.base,
since it has a different consumer (ToolRegistry) than LLMProvider does.
VectorStore and MemoryStore interfaces will be added here in the
phases that introduce their first real consumer.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass
class ToolCall:
    """A model's request to invoke a tool, in provider-neutral form."""

    name: str
    arguments: dict[str, Any]
    id: str | None = None


@dataclass
class ToolSpec:
    """A tool's shape as advertised to an LLMProvider -- name/description/JSON-schema
    parameters only, no execute(). The Tool interface (in app.tools.base) is where
    execution lives; this is just what gets sent over the wire to the model."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class Message:
    role: Role
    content: str
    name: str | None = None  # tool name, populated when role == Role.TOOL
    tool_calls: list[ToolCall] | None = None  # populated on assistant messages that requested tools
    tool_call_id: str | None = None  # populated on Role.TOOL messages, for bookkeeping only
    # Base64-encoded images for vision models (the screen helper). Sent to
    # the model only: memory stores keep `content` and never these.
    images: list[str] | None = None


@dataclass
class ModelResponse:
    content: str
    model: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_seconds: float | None = None


class LLMProvider(ABC):
    """Contract for any chat-capable local or remote language model backend.

    The agent core (and everything above it) must only ever depend on
    this interface, never on a concrete provider such as OllamaProvider.
    """

    @abstractmethod
    def chat(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        tools: list[ToolSpec] | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        """Send a list of messages (optionally offering tools) and return one response.

        Implementations that support native tool calling should populate
        ModelResponse.tool_calls; providers that don't support it should
        simply ignore `tools` and always return an empty tool_calls list.
        """
        raise NotImplementedError

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if this provider can currently serve requests."""
        raise NotImplementedError

    @abstractmethod
    def list_models(self) -> list[str]:
        """Return the identifiers of models this provider can currently serve."""
        raise NotImplementedError
