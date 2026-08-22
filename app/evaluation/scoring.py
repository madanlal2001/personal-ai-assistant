"""
Deterministic scoring: turns (BenchmarkTask, real AgentState) into a
TaskResult with one primary FailureCategory.

Pure functions only -- no I/O, no Ollama, no SQLite. Everything scoring
needs (which tools were offered/called, which memory ids and document
sources were actually included in the prompt, the assembled message
content) comes from AgentState's Phase 6 diagnostic fields, which the
evaluation runner collects from a real Agent.run() call. This module
never touches AgentState.messages beyond read-only substring checks and
never re-runs anything -- it only classifies what already happened.

FAILURE TAXONOMY (see docs/evaluation.md for full definitions):
  correct, wrong_tool, unnecessary_tool, tool_failure, retrieval_failure,
  memory_failure, context_failure, model_answer_failure, timeout,
  system_error, not_evaluated

A task can exhibit more than one issue; classify_failure always returns
exactly one PRIMARY category, chosen by the priority order documented in
_classify below -- "success=false" alone is not enough for engineering
analysis, so this is the mechanism that keeps failures analyzable.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from app.core.state import AgentState
from app.evaluation.schema import BenchmarkTask, TaskResult


class FailureCategory(str, Enum):
    CORRECT = "correct"
    WRONG_TOOL = "wrong_tool"
    UNNECESSARY_TOOL = "unnecessary_tool"
    TOOL_FAILURE = "tool_failure"
    RETRIEVAL_FAILURE = "retrieval_failure"
    MEMORY_FAILURE = "memory_failure"
    CONTEXT_FAILURE = "context_failure"
    MODEL_ANSWER_FAILURE = "model_answer_failure"
    TIMEOUT = "timeout"
    SYSTEM_ERROR = "system_error"
    NOT_EVALUATED = "not_evaluated"


@dataclass
class SystemChecks:
    """Intermediate, independently-inspectable system-level check
    results -- exposed on TaskResult.retrieval_details so a human
    reviewing a failure can see exactly which check(s) drove the
    classification, not just the final category."""

    tools_missing: list[str]
    tools_extra: list[str]
    memory_hit: bool | None
    retrieval_hit: bool | None
    retrieval_recall_at_1: bool | None
    source_cited: bool | None
    answer_correct: bool | None


def context_contains_all(state: AgentState, substrings: list[str]) -> bool:
    """True if every substring appears somewhere in the assembled prompt
    actually sent to the model (state.messages) -- a direct, text-level
    check of what the model saw, independent of what it then said."""
    full_text = "\n".join(m.content for m in state.messages).lower()
    return all(s.lower() in full_text for s in substrings)


def answer_matches_any(final_answer: str | None, accepted_substrings: list[str]) -> bool:
    text = (final_answer or "").lower()
    return any(s.lower() in text for s in accepted_substrings)


def score_task(
    task: BenchmarkTask,
    state: AgentState,
    latency_seconds: float,
    retrieved_document_sources: list[str] | None = None,
) -> TaskResult:
    retrieved_document_sources = retrieved_document_sources or []
    actual_tools = [tc.name for tc in state.tool_calls]
    tools_offered = state.selected_tool_names

    tool_execution_details: list[dict[str, Any]] = [
        {
            "tool": r.tool_call.name,
            "arguments": r.tool_call.arguments,
            "success": r.success,
            "error": r.error,
            "execution_seconds": (r.metadata or {}).get("execution_seconds"),
        }
        for r in state.tool_results
    ]

    checks = _run_system_checks(task, state, actual_tools, retrieved_document_sources)

    failure_category, success = _classify(task, state, checks)

    retrieval_details = {
        "retrieval_hit": checks.retrieval_hit,
        "retrieval_recall_at_1": checks.retrieval_recall_at_1,
        "source_cited": checks.source_cited,
        "memory_hit": checks.memory_hit,
        "answer_correct": checks.answer_correct,
        "tools_missing": checks.tools_missing,
        "tools_extra": checks.tools_extra,
    }

    return TaskResult(
        task_id=task.id,
        category=task.category,
        prompt=task.prompt,
        expected_behavior=task.expected_behavior,
        actual_tools=actual_tools,
        tools_offered=tools_offered,
        retrieved_memory_ids=state.included_memory_ids,
        retrieved_document_sources=retrieved_document_sources,
        final_answer=state.final_response or "",
        success=success,
        failure_category=failure_category.value,
        iterations=state.iteration,
        status=state.status.value,
        latency_seconds=round(latency_seconds, 4),
        retrieval_latency_seconds=state.retrieval_latency_seconds,
        tool_execution_details=tool_execution_details,
        retrieval_details=retrieval_details,
        error="; ".join(state.errors) if state.errors else None,
    )


def _run_system_checks(
    task: BenchmarkTask, state: AgentState, actual_tools: list[str], retrieved_document_sources: list[str]
) -> SystemChecks:
    expected_set = set(task.expected_tools)
    actual_set = set(actual_tools)
    tools_missing = sorted(expected_set - actual_set)
    tools_extra = sorted(actual_set - expected_set - set(task.acceptable_extra_tools))

    memory_hit = None
    if task.requires_memory and task.expected_context_contains:
        memory_hit = context_contains_all(state, task.expected_context_contains)
    elif task.requires_memory and task.expected_context_not_contains:
        # Negative check -- e.g. verifying a deleted memory no longer
        # surfaces. "Hit" here means the check passed (content stayed absent).
        full_text = "\n".join(m.content for m in state.messages).lower()
        memory_hit = all(s.lower() not in full_text for s in task.expected_context_not_contains)

    retrieval_hit = None
    retrieval_recall_at_1 = None
    if task.requires_rag and task.expected_source:
        retrieval_hit = task.expected_source in retrieved_document_sources
        retrieval_recall_at_1 = (
            len(retrieved_document_sources) > 0 and retrieved_document_sources[0] == task.expected_source
        )
    elif task.requires_rag and task.expect_no_retrieval:
        retrieval_hit = len(retrieved_document_sources) == 0

    source_cited = None
    if task.requires_rag and task.expected_source:
        source_cited = task.expected_source.lower() in (state.final_response or "").lower()

    answer_correct = None
    if task.expected_answer_contains and not task.open_ended:
        answer_correct = answer_matches_any(state.final_response, task.expected_answer_contains)

    return SystemChecks(
        tools_missing=tools_missing,
        tools_extra=tools_extra,
        memory_hit=memory_hit,
        retrieval_hit=retrieval_hit,
        retrieval_recall_at_1=retrieval_recall_at_1,
        source_cited=source_cited,
        answer_correct=answer_correct,
    )


def _classify(task: BenchmarkTask, state: AgentState, checks: SystemChecks) -> tuple[FailureCategory, bool | None]:
    # 1. Hard system failures take priority over everything else -- if the
    #    run errored or ran out of iterations, nothing downstream is
    #    meaningful to classify further.
    if state.status.value == "error":
        combined_error = " ".join(state.errors).lower()
        if "timeout" in combined_error or "timed out" in combined_error:
            return FailureCategory.TIMEOUT, False
        return FailureCategory.SYSTEM_ERROR, False
    if state.status.value == "max_iterations_reached":
        return FailureCategory.SYSTEM_ERROR, False

    # 2. Tool selection, with a distinct path for tasks that deliberately
    #    expect a tool to fail gracefully (failure-handling benchmark
    #    cases) -- there, a failed tool call is the correct outcome, not
    #    a bug, as long as the agent still produced a coherent response.
    if task.expect_tool_failure:
        any_tool_failed = any(not r.success for r in state.tool_results)
        produced_response = bool((state.final_response or "").strip())
        if not (any_tool_failed and produced_response):
            return FailureCategory.TOOL_FAILURE, False
    else:
        if checks.tools_missing:
            return FailureCategory.WRONG_TOOL, False
        if checks.tools_extra:
            return FailureCategory.UNNECESSARY_TOOL, False
        # An expected tool was called but failed for a reason the task
        # didn't anticipate (e.g. a real bug, not a deliberate test case).
        unexpected_tool_failure = any(
            not r.success and r.tool_call.name in set(task.expected_tools) for r in state.tool_results
        )
        if unexpected_tool_failure:
            return FailureCategory.TOOL_FAILURE, False

    # 3. System-level retrieval/memory checks, independent of the final
    #    answer -- this is what lets "the system found the right thing"
    #    be distinguished from "the model used it."
    if task.requires_memory and checks.memory_hit is False:
        return FailureCategory.MEMORY_FAILURE, False
    if task.requires_rag and checks.retrieval_hit is False:
        return FailureCategory.RETRIEVAL_FAILURE, False

    # 4. Open-ended tasks (or tasks with no automatic answer criteria)
    #    stop here -- correctness is for manual review, not invented.
    if task.open_ended or checks.answer_correct is None:
        return FailureCategory.NOT_EVALUATED, None

    # 5. Answer correctness, now that we know whether the system-level
    #    context was actually right.
    if not checks.answer_correct:
        system_context_was_correct = (task.requires_memory and checks.memory_hit) or (
            task.requires_rag and checks.retrieval_hit
        )
        if system_context_was_correct:
            return FailureCategory.CONTEXT_FAILURE, False
        return FailureCategory.MODEL_ANSWER_FAILURE, False

    return FailureCategory.CORRECT, True
