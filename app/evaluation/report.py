"""
Aggregate metrics and a human-readable report, computed from a list of
TaskResult. Every metric here follows one rule: only compute it over the
subset of tasks that actually carry the information it needs, and record
how many tasks that was (`n`). A metric with `n=0` is reported as `null`,
never a fabricated number -- see docs/evaluation.md.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from app.evaluation.schema import TaskResult


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator > 0 else None


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def compute_summary(results: list[TaskResult]) -> dict[str, Any]:
    total = len(results)

    # Tasks that reached tool-selection classification at all (excludes
    # hard system errors, which never got that far). Deliberate
    # tool-failure tests never land on wrong_tool/unnecessary_tool by
    # construction (see scoring._classify), so no extra exclusion is
    # needed for them here.
    tool_selection_pool = [r for r in results if r.failure_category not in {"system_error", "timeout"}]

    correct_tool_selection = sum(
        1 for r in tool_selection_pool if r.failure_category not in {"wrong_tool", "unnecessary_tool"}
    )
    unnecessary_tool_count = sum(1 for r in results if r.failure_category == "unnecessary_tool")

    scored_pool = [r for r in results if r.success is not None]
    correct_count = sum(1 for r in scored_pool if r.success)

    all_tool_calls = [t for r in results for t in r.tool_execution_details]
    successful_tool_calls = sum(1 for t in all_tool_calls if t["success"])

    rag_pool = [r for r in results if r.retrieval_details.get("retrieval_hit") is not None]
    rag_recall_at_k = _rate(sum(1 for r in rag_pool if r.retrieval_details["retrieval_hit"]), len(rag_pool))
    rag_recall_at_1_pool = [r for r in rag_pool if r.retrieval_details.get("retrieval_recall_at_1") is not None]
    rag_recall_at_1 = _rate(
        sum(1 for r in rag_recall_at_1_pool if r.retrieval_details["retrieval_recall_at_1"]), len(rag_recall_at_1_pool)
    )
    rag_hit_pool = [r for r in rag_pool if r.retrieval_details["retrieval_hit"]]
    rag_source_cited_pool = [r for r in rag_hit_pool if r.retrieval_details.get("source_cited") is not None]
    rag_source_correctness = _rate(
        sum(1 for r in rag_source_cited_pool if r.retrieval_details["source_cited"]), len(rag_source_cited_pool)
    )

    memory_pool = [r for r in results if r.retrieval_details.get("memory_hit") is not None]
    memory_correctness = _rate(sum(1 for r in memory_pool if r.retrieval_details["memory_hit"]), len(memory_pool))

    deterministic_pool = [r for r in results if r.retrieval_details.get("answer_correct") is not None]
    deterministic_answer_correctness = _rate(
        sum(1 for r in deterministic_pool if r.retrieval_details["answer_correct"]), len(deterministic_pool)
    )

    latencies = [r.latency_seconds for r in results]
    iterations = [float(r.iterations) for r in results]
    tool_latencies = [
        t["execution_seconds"] for t in all_tool_calls if t.get("execution_seconds") is not None
    ]
    retrieval_latencies = [r.retrieval_latency_seconds for r in results if r.retrieval_latency_seconds is not None]

    error_count = sum(1 for r in results if r.failure_category in {"system_error", "timeout"})

    failure_breakdown = dict(Counter(r.failure_category for r in results))

    category_breakdown: dict[str, dict[str, Any]] = {}
    for category in sorted({r.category for r in results}):
        cat_results = [r for r in results if r.category == category]
        cat_scored = [r for r in cat_results if r.success is not None]
        category_breakdown[category] = {
            "n": len(cat_results),
            "success_rate": _rate(sum(1 for r in cat_scored if r.success), len(cat_scored)),
            "n_scored": len(cat_scored),
            "failure_categories": dict(Counter(r.failure_category for r in cat_results)),
        }

    return {
        "total_tasks": total,
        "overall_success_rate": {"value": _rate(correct_count, len(scored_pool)), "n": len(scored_pool)},
        "tool_selection_accuracy": {
            "value": _rate(correct_tool_selection, len(tool_selection_pool)),
            "n": len(tool_selection_pool),
        },
        "unnecessary_tool_call_rate": {"value": _rate(unnecessary_tool_count, total), "n": total},
        "tool_execution_success_rate": {
            "value": _rate(successful_tool_calls, len(all_tool_calls)),
            "n": len(all_tool_calls),
        },
        "rag_recall_at_k": {"value": rag_recall_at_k, "n": len(rag_pool)},
        "rag_recall_at_1": {"value": rag_recall_at_1, "n": len(rag_recall_at_1_pool)},
        "rag_source_correctness": {"value": rag_source_correctness, "n": len(rag_source_cited_pool)},
        "memory_retrieval_correctness": {"value": memory_correctness, "n": len(memory_pool)},
        "deterministic_answer_correctness": {
            "value": deterministic_answer_correctness,
            "n": len(deterministic_pool),
        },
        "avg_iterations": {"value": _mean(iterations), "n": len(iterations)},
        "avg_latency_seconds": {"value": _mean(latencies), "n": len(latencies)},
        "avg_tool_execution_latency_seconds": {"value": _mean(tool_latencies), "n": len(tool_latencies)},
        "avg_retrieval_latency_seconds": {"value": _mean(retrieval_latencies), "n": len(retrieval_latencies)},
        "error_rate": {"value": _rate(error_count, total), "n": total},
        "failure_category_breakdown": failure_breakdown,
        "category_breakdown": category_breakdown,
        "not_evaluated_count": sum(1 for r in results if r.success is None),
    }


def _fmt_pct(metric: dict[str, Any]) -> str:
    if metric["value"] is None:
        return f"N/A (n=0)"
    return f"{metric['value'] * 100:.1f}% (n={metric['n']})"


def _fmt_num(metric: dict[str, Any], unit: str = "") -> str:
    if metric["value"] is None:
        return f"N/A (n=0)"
    return f"{metric['value']}{unit} (n={metric['n']})"


def format_report(summary: dict[str, Any], run_metadata: dict[str, Any]) -> str:
    lines = []
    lines.append("## Evaluation Summary")
    lines.append("")
    lines.append(f"Model: {run_metadata.get('model_name')}")
    lines.append(f"Provider: {run_metadata.get('provider')}")
    lines.append(f"Benchmark version: {run_metadata.get('benchmark_version')}")
    lines.append(f"Tasks: {summary['total_tasks']}")
    lines.append(f"Timestamp: {run_metadata.get('timestamp')}")
    lines.append(f"Git commit: {run_metadata.get('git_commit')}")
    lines.append("")
    lines.append(f"Overall success: {_fmt_pct(summary['overall_success_rate'])}")
    lines.append(f"Tool selection accuracy: {_fmt_pct(summary['tool_selection_accuracy'])}")
    lines.append(f"Unnecessary tool-call rate: {_fmt_pct(summary['unnecessary_tool_call_rate'])}")
    lines.append(f"Tool execution success rate: {_fmt_pct(summary['tool_execution_success_rate'])}")
    lines.append(f"Memory retrieval correctness: {_fmt_pct(summary['memory_retrieval_correctness'])}")
    lines.append(f"RAG retrieval recall@1: {_fmt_pct(summary['rag_recall_at_1'])}")
    lines.append(f"RAG retrieval recall@k: {_fmt_pct(summary['rag_recall_at_k'])}")
    lines.append(f"RAG source correctness: {_fmt_pct(summary['rag_source_correctness'])}")
    lines.append(f"Deterministic answer correctness: {_fmt_pct(summary['deterministic_answer_correctness'])}")
    lines.append(f"Error rate: {_fmt_pct(summary['error_rate'])}")
    lines.append(f"Not automatically evaluated (open-ended): {summary['not_evaluated_count']}")
    lines.append("")
    lines.append(f"Avg iterations: {_fmt_num(summary['avg_iterations'])}")
    lines.append(f"Avg end-to-end latency: {_fmt_num(summary['avg_latency_seconds'], 's')}")
    lines.append(f"Avg tool execution latency: {_fmt_num(summary['avg_tool_execution_latency_seconds'], 's')}")
    lines.append(f"Avg RAG retrieval latency: {_fmt_num(summary['avg_retrieval_latency_seconds'], 's')}")
    lines.append("")
    lines.append("### Failure category breakdown")
    lines.append("")
    for category, count in sorted(summary["failure_category_breakdown"].items(), key=lambda kv: -kv[1]):
        lines.append(f"- {category}: {count}")
    lines.append("")
    lines.append("### Breakdown by task category")
    lines.append("")
    for category, data in summary["category_breakdown"].items():
        success_str = _fmt_pct({"value": data["success_rate"], "n": data["n_scored"]})
        lines.append(f"- **{category}** (n={data['n']}): success {success_str}")
        for failure_cat, count in data["failure_categories"].items():
            if failure_cat != "correct":
                lines.append(f"    - {failure_cat}: {count}")

    return "\n".join(lines)
