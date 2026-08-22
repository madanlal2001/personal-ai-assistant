"""
Benchmark task schema and result types for the evaluation framework.

BenchmarkTask describes one reproducible test case, loaded from
app/evaluation/benchmark.json. TaskResult captures what actually
happened when the real production Agent ran that task -- including
system-level diagnostics (which memories/RAG chunks were actually
included in the prompt, which tools were offered vs. called) kept
separate from final-answer text, specifically so a memory/RAG system
failure can be distinguished from the LLM simply not using correct
context it was given. See docs/evaluation.md.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SetupStep:
    """One action taken before the task's real prompt runs.

    type="chat": a prior conversational turn, run through the real Agent
    in the same session, to build genuine conversation history.
    type="memory_add": a long-term memory stored directly via
    MemoryStore.store_memory (mirrors what /memory add does -- explicit,
    deterministic, not model-mediated), used both to set up the memory a
    task should retrieve and to add realistic distractor memories.
    """

    type: str
    content: str
    category: str = "other"  # only used for type="memory_add"


@dataclass
class BenchmarkTask:
    id: str
    category: str
    prompt: str
    expected_behavior: str
    expected_tools: list[str] = field(default_factory=list)
    acceptable_extra_tools: list[str] = field(default_factory=list)  # not penalized as "unnecessary" if also called
    expected_answer_contains: list[str] | None = None  # ANY-of match, case-insensitive
    expected_context_contains: list[str] | None = None  # ALL-of match against assembled prompt content
    expected_context_not_contains: list[str] | None = None  # ALL-of-absent match (e.g. verifying a deleted memory is gone)
    requires_memory: bool = False
    requires_rag: bool = False
    expect_no_retrieval: bool = False  # correct behavior is retrieving nothing (negative RAG case)
    difficulty: str = "easy"
    setup: list[SetupStep] = field(default_factory=list)
    expected_source: str | None = None
    expect_tool_failure: bool = False
    open_ended: bool = False
    notes: str = ""

    @staticmethod
    def from_dict(d: dict[str, Any]) -> BenchmarkTask:
        setup = [
            SetupStep(type=s["type"], content=s["content"], category=s.get("category", "other"))
            for s in d.get("setup", [])
        ]
        return BenchmarkTask(
            id=d["id"],
            category=d["category"],
            prompt=d["prompt"],
            expected_behavior=d["expected_behavior"],
            expected_tools=d.get("expected_tools", []),
            acceptable_extra_tools=d.get("acceptable_extra_tools", []),
            expected_answer_contains=d.get("expected_answer_contains"),
            expected_context_contains=d.get("expected_context_contains"),
            expected_context_not_contains=d.get("expected_context_not_contains"),
            requires_memory=d.get("requires_memory", False),
            requires_rag=d.get("requires_rag", False),
            expect_no_retrieval=d.get("expect_no_retrieval", False),
            difficulty=d.get("difficulty", "easy"),
            setup=setup,
            expected_source=d.get("expected_source"),
            expect_tool_failure=d.get("expect_tool_failure", False),
            open_ended=d.get("open_ended", False),
            notes=d.get("notes", ""),
        )


@dataclass
class Benchmark:
    version: str
    tasks: list[BenchmarkTask]


def load_benchmark(path: str | Path) -> Benchmark:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    tasks = [BenchmarkTask.from_dict(t) for t in data["tasks"]]
    ids = [t.id for t in tasks]
    if len(ids) != len(set(ids)):
        duplicates = {i for i in ids if ids.count(i) > 1}
        raise ValueError(f"duplicate task ids in benchmark file: {duplicates}")
    return Benchmark(version=data.get("version", "unknown"), tasks=tasks)


@dataclass
class TaskResult:
    task_id: str
    category: str
    prompt: str
    expected_behavior: str
    actual_tools: list[str]
    tools_offered: list[str]
    retrieved_memory_ids: list[int]
    retrieved_document_sources: list[str]
    final_answer: str
    success: bool | None  # None = not automatically scored (open-ended)
    failure_category: str
    iterations: int
    status: str
    latency_seconds: float
    retrieval_latency_seconds: float | None
    tool_execution_details: list[dict[str, Any]]
    retrieval_details: dict[str, Any]
    error: str | None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "category": self.category,
            "prompt": self.prompt,
            "expected_behavior": self.expected_behavior,
            "actual_tools": self.actual_tools,
            "tools_offered": self.tools_offered,
            "retrieved_memory_ids": self.retrieved_memory_ids,
            "retrieved_document_sources": self.retrieved_document_sources,
            "final_answer": self.final_answer,
            "success": self.success,
            "failure_category": self.failure_category,
            "iterations": self.iterations,
            "status": self.status,
            "latency_seconds": self.latency_seconds,
            "retrieval_latency_seconds": self.retrieval_latency_seconds,
            "tool_execution_details": self.tool_execution_details,
            "retrieval_details": self.retrieval_details,
            "error": self.error,
            "notes": self.notes,
        }
