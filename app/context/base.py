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

V1.1 corrective pass adds `select_tools`: build_context() picks tools
once, but a run can span multiple iterations (a tool executes, its
result comes back, the model is asked again), and which tools make
sense can change mid-run -- e.g. a calculation tool that fabricated
values instead of reading a file (docs/evaluation.md,
d2_file_analysis_column_mean) should stay hidden until a file-reading
tool has actually returned real data, then become available for a
downstream calculation (i2_multi_step_min_then_multiply). Agent calls
select_tools() again before each iteration after the first, passing
which tools have actually succeeded so far -- build_context() itself
calls it once internally (with no successes yet) for the initial
selection, so there is exactly one place this heuristic lives.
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
    # Best (highest) similarity score among the RAG chunks actually
    # included, or None if none were. Lets Agent re-derive the same
    # "is RAG authoritative here" signal for later select_tools() calls
    # without re-touching the retriever or RAG internals.
    rag_top_score: float | None = None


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
        background: str = "",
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
        `background` is optional, already-framed text (e.g. the diary of
        earlier conversations) placed right after the system prompt.
        """
        raise NotImplementedError

    @abstractmethod
    def select_tools(
        self,
        *,
        user_request: str,
        available_tools: list[Tool],
        task_category: str | None = None,
        has_relevant_memory: bool = False,
        rag_top_score: float | None = None,
        succeeded_tool_names: frozenset[str] = frozenset(),
    ) -> list[ToolSpec]:
        """Select which tools to offer for the NEXT model call.

        Stateless per call -- takes the current run's history as an
        explicit argument rather than mutating anything. build_context()
        calls this once internally (succeeded_tool_names empty) for the
        first iteration's tool list; Agent calls it again before each
        subsequent iteration with the growing set of tool names that have
        actually succeeded so far this run, so an implementation MAY
        progressively change what it offers based on what has actually
        happened (see module docstring). Implementations with no such
        dynamic behavior may simply ignore `succeeded_tool_names` and
        return the same selection every time.
        """
        raise NotImplementedError
