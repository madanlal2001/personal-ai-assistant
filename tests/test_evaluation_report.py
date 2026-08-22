from app.evaluation.report import compute_summary, format_report
from app.evaluation.schema import TaskResult


def make_result(**overrides) -> TaskResult:
    defaults = dict(
        task_id="t1", category="arithmetic", prompt="p", expected_behavior="b",
        actual_tools=[], tools_offered=[], retrieved_memory_ids=[], retrieved_document_sources=[],
        final_answer="answer", success=True, failure_category="correct", iterations=1,
        status="success", latency_seconds=1.0, retrieval_latency_seconds=None,
        tool_execution_details=[], retrieval_details={}, error=None,
    )
    defaults.update(overrides)
    return TaskResult(**defaults)


def test_overall_success_rate():
    results = [
        make_result(success=True, failure_category="correct"),
        make_result(success=False, failure_category="model_answer_failure"),
        make_result(success=True, failure_category="correct"),
    ]

    summary = compute_summary(results)

    assert summary["overall_success_rate"]["value"] == round(2 / 3, 4)
    assert summary["overall_success_rate"]["n"] == 3


def test_success_rate_excludes_not_evaluated():
    results = [
        make_result(success=True, failure_category="correct"),
        make_result(success=None, failure_category="not_evaluated"),
    ]

    summary = compute_summary(results)

    assert summary["overall_success_rate"]["value"] == 1.0
    assert summary["overall_success_rate"]["n"] == 1
    assert summary["not_evaluated_count"] == 1


def test_metric_is_null_when_no_data():
    results = [make_result(success=True, failure_category="correct")]  # no RAG tasks at all

    summary = compute_summary(results)

    assert summary["rag_recall_at_1"]["value"] is None
    assert summary["rag_recall_at_1"]["n"] == 0


def test_tool_selection_accuracy():
    results = [
        make_result(failure_category="correct"),
        make_result(failure_category="wrong_tool"),
        make_result(failure_category="unnecessary_tool"),
        make_result(failure_category="correct"),
    ]

    summary = compute_summary(results)

    assert summary["tool_selection_accuracy"]["value"] == round(2 / 4, 4)


def test_unnecessary_tool_call_rate():
    results = [
        make_result(failure_category="unnecessary_tool"),
        make_result(failure_category="correct"),
        make_result(failure_category="correct"),
        make_result(failure_category="correct"),
    ]

    summary = compute_summary(results)

    assert summary["unnecessary_tool_call_rate"]["value"] == 0.25


def test_tool_execution_success_rate():
    results = [
        make_result(tool_execution_details=[{"tool": "a", "success": True}, {"tool": "b", "success": False}]),
        make_result(tool_execution_details=[{"tool": "c", "success": True}]),
    ]

    summary = compute_summary(results)

    assert summary["tool_execution_success_rate"]["value"] == round(2 / 3, 4)
    assert summary["tool_execution_success_rate"]["n"] == 3


def test_rag_recall_metrics():
    results = [
        make_result(
            category="rag_retrieval",
            retrieval_details={"retrieval_hit": True, "retrieval_recall_at_1": True, "source_cited": True},
        ),
        make_result(
            category="rag_retrieval",
            retrieval_details={"retrieval_hit": False, "retrieval_recall_at_1": False},
        ),
    ]

    summary = compute_summary(results)

    assert summary["rag_recall_at_k"]["value"] == 0.5
    assert summary["rag_recall_at_k"]["n"] == 2
    assert summary["rag_recall_at_1"]["value"] == 0.5


def test_rag_source_correctness_only_over_hits():
    results = [
        make_result(retrieval_details={"retrieval_hit": True, "source_cited": True}),
        make_result(retrieval_details={"retrieval_hit": True, "source_cited": False}),
        make_result(retrieval_details={"retrieval_hit": False}),  # excluded -- no hit to cite
    ]

    summary = compute_summary(results)

    assert summary["rag_source_correctness"]["value"] == 0.5
    assert summary["rag_source_correctness"]["n"] == 2


def test_memory_retrieval_correctness():
    results = [
        make_result(retrieval_details={"memory_hit": True}),
        make_result(retrieval_details={"memory_hit": True}),
        make_result(retrieval_details={"memory_hit": False}),
    ]

    summary = compute_summary(results)

    assert summary["memory_retrieval_correctness"]["value"] == round(2 / 3, 4)


def test_avg_latency_and_iterations():
    results = [
        make_result(latency_seconds=2.0, iterations=1),
        make_result(latency_seconds=4.0, iterations=3),
    ]

    summary = compute_summary(results)

    assert summary["avg_latency_seconds"]["value"] == 3.0
    assert summary["avg_iterations"]["value"] == 2.0


def test_avg_tool_execution_latency_ignores_missing_values():
    results = [
        make_result(
            tool_execution_details=[
                {"tool": "a", "success": True, "execution_seconds": 0.1},
                {"tool": "b", "success": True, "execution_seconds": None},
            ]
        ),
    ]

    summary = compute_summary(results)

    assert summary["avg_tool_execution_latency_seconds"]["value"] == 0.1
    assert summary["avg_tool_execution_latency_seconds"]["n"] == 1


def test_error_rate():
    results = [
        make_result(failure_category="system_error"),
        make_result(failure_category="timeout"),
        make_result(failure_category="correct"),
        make_result(failure_category="correct"),
    ]

    summary = compute_summary(results)

    assert summary["error_rate"]["value"] == 0.5


def test_failure_category_breakdown():
    results = [
        make_result(failure_category="correct"),
        make_result(failure_category="correct"),
        make_result(failure_category="wrong_tool"),
    ]

    summary = compute_summary(results)

    assert summary["failure_category_breakdown"] == {"correct": 2, "wrong_tool": 1}


def test_category_breakdown_per_task_category():
    results = [
        make_result(category="arithmetic", success=True, failure_category="correct"),
        make_result(category="arithmetic", success=False, failure_category="wrong_tool"),
        make_result(category="rag_retrieval", success=True, failure_category="correct"),
    ]

    summary = compute_summary(results)

    assert summary["category_breakdown"]["arithmetic"]["n"] == 2
    assert summary["category_breakdown"]["arithmetic"]["success_rate"] == 0.5
    assert summary["category_breakdown"]["rag_retrieval"]["success_rate"] == 1.0


def test_format_report_produces_readable_text():
    results = [make_result(success=True, failure_category="correct")]
    summary = compute_summary(results)
    metadata = {
        "model_name": "qwen2.5:3b-instruct", "provider": "Ollama", "benchmark_version": "1.0",
        "timestamp": "2026-01-01T00:00:00Z", "git_commit": None,
    }

    report = format_report(summary, metadata)

    assert "Evaluation Summary" in report
    assert "qwen2.5:3b-instruct" in report
    assert "Overall success" in report
    assert "N/A (n=0)" in report  # e.g. RAG metrics with no RAG tasks present


def test_empty_results_does_not_crash():
    summary = compute_summary([])
    assert summary["total_tasks"] == 0
    assert summary["overall_success_rate"]["value"] is None
