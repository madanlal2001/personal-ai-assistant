"""
Explicit agent execution state. Plain dataclasses -- no state-management
framework. Kept serializable via to_dict() (safe to json.dumps) for
logging or future persistence.

The `included_*`/`selected_tool_names`/`retrieval_latency_seconds` fields
(Phase 6) surface diagnostics ContextManager already computes internally
(see app.context.base.AssembledContext) but previously discarded once
`Agent` built its message list. They exist specifically so a caller (the
evaluation framework, or any future caller) can tell "the system
retrieved/offered the right thing" apart from "the model used it
correctly" -- e.g. was the expected long-term memory actually present in
the prompt (included_memory_ids), regardless of what the model then said.
Purely additive: nothing about the agent loop's decisions changes because
these are recorded.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from app.core.interfaces import Message, ToolCall


class AgentStatus(str, Enum):
    RUNNING = "running"
    SUCCESS = "success"
    MAX_ITERATIONS_REACHED = "max_iterations_reached"
    ERROR = "error"


@dataclass
class ToolExecutionRecord:
    tool_call: ToolCall
    result_content: str
    success: bool
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentState:
    request: str
    messages: list[Message] = field(default_factory=list)
    selected_model: str | None = None
    selected_provider: str | None = None
    task_category: str | None = None
    iteration: int = 0
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolExecutionRecord] = field(default_factory=list)
    final_response: str | None = None
    errors: list[str] = field(default_factory=list)
    status: AgentStatus = AgentStatus.RUNNING
    # Phase 6 diagnostics -- see module docstring.
    selected_tool_names: list[str] = field(default_factory=list)
    included_memory_ids: list[int] = field(default_factory=list)
    included_chunk_ids: list[str] = field(default_factory=list)
    included_history_count: int = 0
    retrieval_latency_seconds: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
