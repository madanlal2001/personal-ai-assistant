"""
Test-only fakes for the agent framework. Not part of the shipped app --
used solely to exercise ModelRouter/Agent/ToolRegistry without a live
Ollama server.
"""

from __future__ import annotations

import re
import zlib
from typing import Any

from app.core.interfaces import LLMProvider, Message, ModelResponse, ToolSpec
from app.logs.base import AgentRunRecord, ExecutionLogger, ToolExecutionLogRecord
from app.memory.base import MemoryRecord, MemoryStore, Session, StoredMessage
from app.rag.base import EmbeddingProvider, Retriever, RetrievedChunk
from app.tools.base import Tool, ToolResult


class FakeLLMProvider(LLMProvider):
    """Queue-driven fake: each chat() call pops the next canned ModelResponse.

    If `raise_error` is set, chat() raises it immediately instead (used to
    simulate provider failure). Every call's arguments are recorded in
    `.calls` for assertions.
    """

    def __init__(
        self,
        responses: list[ModelResponse] | None = None,
        available: bool = True,
        models: list[str] | None = None,
        raise_error: Exception | None = None,
    ) -> None:
        self._responses = list(responses or [])
        self._available = available
        self._models = models or []
        self._raise_error = raise_error
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        tools: list[ToolSpec] | None = None,
        **kwargs: Any,
    ) -> ModelResponse:
        self.calls.append({"messages": list(messages), "model": model, "tools": tools})
        if self._raise_error is not None:
            raise self._raise_error
        if not self._responses:
            raise AssertionError("FakeLLMProvider ran out of queued responses")
        return self._responses.pop(0)

    def is_available(self) -> bool:
        return self._available

    def list_models(self) -> list[str]:
        return self._models


class DummyTool(Tool):
    """Minimal tool used only to exercise the tool framework in tests."""

    def __init__(
        self,
        name: str = "dummy_tool",
        result: ToolResult | None = None,
        raises: Exception | None = None,
    ) -> None:
        self._name = name
        self._result = result or ToolResult(success=True, output="dummy result")
        self._raises = raises
        self.received_arguments: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return "A dummy tool used only for testing the tool framework."

    @property
    def input_schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}, "additionalProperties": True}

    def execute(self, arguments: dict[str, Any]) -> ToolResult:
        self.received_arguments.append(arguments)
        if self._raises is not None:
            raise self._raises
        return self._result


class FakeMemoryStore(MemoryStore):
    """In-memory MemoryStore. `raise_on` names methods that should raise
    (simulating a database failure) instead of their normal behavior."""

    def __init__(self, raise_on: set[str] | None = None) -> None:
        self._sessions: dict[str, Session] = {}
        self._messages: dict[str, list[StoredMessage]] = {}
        self._memories: list[MemoryRecord] = []
        self._next_memory_id = 1
        self._raise_on = raise_on or set()

    def _maybe_raise(self, name: str) -> None:
        if name in self._raise_on:
            raise RuntimeError(f"simulated {name} failure")

    def create_session(self) -> Session:
        self._maybe_raise("create_session")
        session_id = f"session-{len(self._sessions) + 1}"
        session = Session(id=session_id, created_at="2026-01-01T00:00:00", updated_at="2026-01-01T00:00:00")
        self._sessions[session_id] = session
        self._messages[session_id] = []
        return session

    def get_session(self, session_id: str) -> Session | None:
        self._maybe_raise("get_session")
        return self._sessions.get(session_id)

    def add_message(self, session_id: str, role: str, content: str) -> None:
        self._maybe_raise("add_message")
        self._messages.setdefault(session_id, []).append(
            StoredMessage(session_id=session_id, role=role, content=content, timestamp="2026-01-01T00:00:00")
        )

    def get_recent_messages(self, session_id: str, limit: int) -> list[StoredMessage]:
        self._maybe_raise("get_recent_messages")
        return self._messages.get(session_id, [])[-limit:]

    def store_memory(
        self,
        content: str,
        category: str,
        source: str,
        memory_type: str | None = None,
        structured_data: dict | None = None,
    ) -> MemoryRecord:
        self._maybe_raise("store_memory")
        record = MemoryRecord(
            id=self._next_memory_id,
            content=content,
            category=category,
            source=source,
            created_at="2026-01-01T00:00:00",
            updated_at="2026-01-01T00:00:00",
            memory_type=memory_type,
            structured_data=structured_data,
        )
        self._next_memory_id += 1
        self._memories.append(record)
        return record

    def retrieve_memories(self, query: str, limit: int) -> list[MemoryRecord]:
        self._maybe_raise("retrieve_memories")
        query_words = set(query.lower().split())
        if not query_words:
            return []
        matched = [m for m in self._memories if query_words & set(m.content.lower().split())]
        return matched[:limit]

    def list_memories(self, category: str | None = None) -> list[MemoryRecord]:
        self._maybe_raise("list_memories")
        if category is not None:
            return [m for m in self._memories if m.category == category]
        return list(self._memories)

    def delete_memory(self, memory_id: int) -> bool:
        self._maybe_raise("delete_memory")
        before = len(self._memories)
        self._memories = [m for m in self._memories if m.id != memory_id]
        return len(self._memories) < before

    def get_latest_user_identity(self, attribute: str = "name") -> MemoryRecord | None:
        self._maybe_raise("get_latest_user_identity")
        for record in reversed(self._memories):
            if record.memory_type == "USER_IDENTITY" and record.structured_data:
                if record.structured_data.get("attribute") == attribute:
                    return record
        return None

    def get_latest_assistant_identity(self, attribute: str = "name") -> MemoryRecord | None:
        self._maybe_raise("get_latest_assistant_identity")
        for record in reversed(self._memories):
            if record.memory_type == "ASSISTANT_IDENTITY" and record.structured_data:
                if record.structured_data.get("attribute") == attribute:
                    return record
        return None

    def find_relationships(
        self, *, entity_name: str | None = None, relationship: str | None = None
    ) -> list[MemoryRecord]:
        self._maybe_raise("find_relationships")
        results = []
        for record in reversed(self._memories):
            if record.memory_type != "RELATIONSHIP" or not record.structured_data:
                continue
            if entity_name is not None and record.structured_data.get("subject", "").lower() != entity_name.lower():
                continue
            if relationship is not None and record.structured_data.get("relationship", "").lower() != relationship.lower():
                continue
            results.append(record)
        return results


class FakeExecutionLogger(ExecutionLogger):
    """In-memory ExecutionLogger. Records everything logged, or raises on
    every call if `raise_always` is set (to simulate a failing DB)."""

    def __init__(self, raise_always: bool = False) -> None:
        self.runs: list[AgentRunRecord] = []
        self.tool_executions: list[ToolExecutionLogRecord] = []
        self._raise_always = raise_always

    def log_run(self, record: AgentRunRecord) -> None:
        if self._raise_always:
            raise RuntimeError("simulated logger failure")
        self.runs.append(record)

    def log_tool_execution(self, record: ToolExecutionLogRecord) -> None:
        if self._raise_always:
            raise RuntimeError("simulated logger failure")
        self.tool_executions.append(record)


class FakeEmbeddingProvider(EmbeddingProvider):
    """Deterministic bag-of-words embedding, for testing RAG components
    without loading a real model. Two texts sharing more words produce
    vectors with higher cosine similarity, which is enough to exercise
    retrieval/threshold logic meaningfully. Uses zlib.crc32 (stable
    across processes), not Python's built-in hash() (randomized per
    process unless PYTHONHASHSEED is fixed)."""

    def __init__(self, dimension: int = 32) -> None:
        self._dimension = dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dimension
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            idx = zlib.crc32(word.encode()) % self._dimension
            vec[idx] += 1.0
        norm = sum(x * x for x in vec) ** 0.5
        if norm > 0:
            vec = [x / norm for x in vec]
        return vec

    @property
    def dimension(self) -> int:
        return self._dimension


class FakeRetriever(Retriever):
    def __init__(self, chunks: list[RetrievedChunk] | None = None, raise_error: Exception | None = None) -> None:
        self._chunks = chunks or []
        self._raise_error = raise_error
        self.calls: list[tuple[str, int]] = []

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        self.calls.append((query, top_k))
        if self._raise_error is not None:
            raise self._raise_error
        return self._chunks[:top_k]
