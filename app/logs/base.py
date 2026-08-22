"""
ExecutionLogger interface: persistent audit trail for agent runs and the
tool calls within them. The Agent depends only on this, never on sqlite3
directly.

Deliberately excludes full tool output text -- `output_size` (character
count) is logged, not the output itself, to avoid duplicating
potentially large content into a second store. See docs/security.md.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolExecutionLogRecord:
    run_id: str
    tool_name: str
    arguments: dict[str, Any]
    success: bool
    duration_seconds: float
    output_size: int
    error: str | None
    timestamp: str


@dataclass
class AgentRunRecord:
    run_id: str
    session_id: str | None
    timestamp: str
    user_request: str
    selected_model: str | None
    task_category: str | None
    status: str
    iteration_count: int
    duration_seconds: float
    tool_call_count: int
    errors: list[str] = field(default_factory=list)


class ExecutionLogger(ABC):
    @abstractmethod
    def log_tool_execution(self, record: ToolExecutionLogRecord) -> None:
        raise NotImplementedError

    @abstractmethod
    def log_run(self, record: AgentRunRecord) -> None:
        raise NotImplementedError
