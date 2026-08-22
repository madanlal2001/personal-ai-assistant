"""
Tool interface.

Concrete tools (Phase 3+: PythonTool, FileTool, WebSearchTool) implement
this. The Agent depends only on this interface, accessed through
ToolRegistry -- never on a concrete tool class.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolResult:
    success: bool
    output: str = ""
    error: str | None = None
    # Structured extras for logging/auditing (e.g. execution_seconds, rows
    # processed, result_count) -- kept separate from `output` so callers
    # don't need to parse it back out of the text shown to the model.
    metadata: dict[str, Any] = field(default_factory=dict)


class Tool(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def description(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def input_schema(self) -> dict[str, Any]:
        """JSON-schema-shaped description of the arguments execute() expects."""
        raise NotImplementedError

    @abstractmethod
    def execute(self, arguments: dict[str, Any]) -> ToolResult:
        raise NotImplementedError
