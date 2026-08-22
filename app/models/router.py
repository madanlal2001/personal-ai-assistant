"""
ModelRouter: deterministic, rule-based selection of an LLMProvider + model
for a given request.

The Agent depends on ModelRouter, never directly on OllamaProvider (or any
other concrete LLMProvider). V1 only ever has one configured local
provider/model, so routing has nothing real to choose between yet -- but
the interface is shaped so a future router could pick among multiple
providers/models by task category, latency, cost, or context requirements
without any change to the Agent.

Classification is plain keyword matching -- no LLM/ML classifier, per
project constraints. Ambiguous or unmatched requests default to GENERAL.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

from app.core.interfaces import LLMProvider, Message

logger = logging.getLogger(__name__)


class TaskCategory(str, Enum):
    GENERAL = "general"
    REASONING = "reasoning"
    CODE = "code"
    DATA_ANALYSIS = "data_analysis"
    TOOL_USE = "tool_use"


@dataclass
class RoutingDecision:
    provider: LLMProvider
    model: str
    category: TaskCategory


# Checked in this order: CODE, DATA_ANALYSIS, TOOL_USE, REASONING, else GENERAL.
_CODE_KEYWORDS = (
    "code", "function", "bug", "script", "python", "class ", "def ",
    "compile", "syntax", "refactor", "stack trace", "exception",
)
_DATA_ANALYSIS_KEYWORDS = (
    "csv", "dataframe", "dataset", "average", "mean of", "sum of",
    "statistics", "plot", "chart", "analyze data", "correlation",
)
_TOOL_USE_KEYWORDS = (
    "search for", "look up", "use the", "call the", "run the", "tool",
)
_REASONING_KEYWORDS = (
    "why", "explain step by step", "prove", "reason about", "logic",
    "because", "step-by-step",
)


class ModelRouter:
    def __init__(self, provider: LLMProvider, default_model: str) -> None:
        self._provider = provider
        self._default_model = default_model

    def route(self, request: str, messages: list[Message] | None = None) -> RoutingDecision:
        category = self._classify(request)
        decision = RoutingDecision(provider=self._provider, model=self._default_model, category=category)
        logger.info(
            "routing decision: category=%s model=%s provider=%s",
            category.value,
            decision.model,
            type(self._provider).__name__,
        )
        return decision

    @staticmethod
    def _classify(request: str) -> TaskCategory:
        text = request.lower()

        if any(kw in text for kw in _CODE_KEYWORDS):
            return TaskCategory.CODE
        if any(kw in text for kw in _DATA_ANALYSIS_KEYWORDS):
            return TaskCategory.DATA_ANALYSIS
        if any(kw in text for kw in _TOOL_USE_KEYWORDS):
            return TaskCategory.TOOL_USE
        if any(kw in text for kw in _REASONING_KEYWORDS):
            return TaskCategory.REASONING
        return TaskCategory.GENERAL
