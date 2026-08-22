"""
ContextManager interface: turns raw candidates (conversation history,
long-term memories, available tools) into what actually gets sent to the
LLM for one request.

Exists because of a concrete Phase 4 observation: with several turns of
conversation history + injected memory + all three tool schemas in one
prompt, qwen2.5:3b-instruct sometimes ignored relevant context and picked
the wrong tool. Direct inspection at the time confirmed the application
built the prompt correctly -- this is a context-discipline problem, not a
memory bug. The response here is to send less, more relevant, more
clearly separated content, not to make the model smarter (out of scope)
or add embeddings (explicitly deferred).

Agent depends only on this interface, never on LocalContextManager's
internals -- a future implementation (e.g. embedding-based relevance)
can replace LocalContextManager without Agent changing, as long as it
satisfies this same contract.

Phase 5B extends this with retrieved RAG chunks as a fourth candidate
input, alongside conversation history, long-term memory, and tools --
same pattern: the caller (Agent) has already fetched/ranked candidates
via Retriever, and ContextManager decides final inclusion, capping, and
labeling. RAG chunks get their own clearly separated
<retrieved_documents> section, framed as untrusted reference material,
never merged into system instructions or the user's message -- see
docs/security.md.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from app.core.interfaces import Message, ToolSpec
from app.memory.base import MemoryRecord, StoredMessage
from app.rag.base import RetrievedChunk
from app.tools.base import Tool


@dataclass
class AssembledContext:
    messages: list[Message]
    tool_specs: list[ToolSpec]
    # Diagnostics for logging/comparison -- not sent to the model, but
    # useful for the before/after experiment and for debugging.
    selected_tool_names: list[str] = field(default_factory=list)
    included_memory_ids: list[int] = field(default_factory=list)
    included_history_count: int = 0
    included_chunk_ids: list[str] = field(default_factory=list)


class ContextManager(ABC):
    @abstractmethod
    def build_context(
        self,
        *,
        system_prompt: str,
        user_request: str,
        conversation_history: list[StoredMessage],
        long_term_memories: list[MemoryRecord],
        available_tools: list[Tool],
        task_category: str | None = None,
        retrieved_chunks: list[RetrievedChunk] | None = None,
    ) -> AssembledContext:
        """Assemble the messages and tool list for one request.

        `conversation_history`, `long_term_memories`, and
        `retrieved_chunks` are candidate pools the caller has already
        fetched/ranked (the memory store and Retriever own their own
        relevance logic -- see docs/architecture.md); this method decides
        what subset of those candidates, plus which tools, actually go
        into the prompt, and how they're labeled/separated.
        `task_category` is an optional hint (e.g. from ModelRouter) that
        MAY be used as a secondary signal for tool relevance --
        implementations must not require it and must not import/depend
        on ModelRouter itself.
        """
        raise NotImplementedError
