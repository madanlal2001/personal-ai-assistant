"""
ToolRegistry: injectable lookup of available tools.

The Agent depends only on this registry (and the Tool interface it
returns) -- it never imports a concrete tool implementation directly.
"""

from __future__ import annotations

from app.tools.base import Tool


class DuplicateToolError(ValueError):
    """Raised when registering a tool name that is already registered."""


class ToolNotFoundError(KeyError):
    """Raised when looking up a tool name that isn't registered."""


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise DuplicateToolError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        if name not in self._tools:
            raise ToolNotFoundError(f"Tool '{name}' is not registered.")
        del self._tools[name]

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolNotFoundError(f"Tool '{name}' is not registered.") from None

    def has(self, name: str) -> bool:
        return name in self._tools

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())
