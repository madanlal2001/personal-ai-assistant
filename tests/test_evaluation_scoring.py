"""
Scoring tests use hand-built AgentState objects (not a real Agent.run())
so the failure-classification logic can be tested precisely and fast,
independent of Ollama/network. This mirrors how app/evaluation/scoring.py
itself only ever reads AgentState -- it never runs anything.
"""

from app.core.interfaces import Message, Role, ToolCall
from app.core.state import AgentState, AgentStatus, ToolExecutionRecord
from app.evaluation.schema import BenchmarkTask
from app.evaluation.scoring import score_task


def make_task(**overrides) -> BenchmarkTask:
    defaults = dict(id="t1", category="test", prompt="test prompt", expected_behavior="test")
    defaults.update(overrides)
    return BenchmarkTask(**defaults)


def make_state(**overrides) -> AgentState:
    defaults = dict(
        request="test prompt",
        messages=[Message(role=Role.SYSTEM, content="sys"), Message(role=Role.USER, content="test prompt")],
        status=AgentStatus.SUCCESS,
        final_response="an answer",
        iteration=1,
    )
    defaults.update(overrides)
    return AgentState(**defaults)


# -- deterministic correctness -----------------------------------------------


def test_correct_no_tool_task():
    task = make_task(expected_tools=[], expected_answer_contains=["cold"])
    state = make_state(final_response="The opposite of hot is cold.")

    result = score_task(task, state, latency_seconds=1.0)

    assert result.success is True
    assert result.failure_category == "correct"


def test_model_answer_failure_when_no_memory_or_rag_involved():
    task = make_task(expected_tools=[], expected_answer_contains=["cold"])
    state = make_state(final_response="The opposite of hot is warm.")

    result = score_task(task, state, latency_seconds=1.0)

    assert result.success is False
    assert result.failure_category == "model_answer_failure"


# -- tool selection -----------------------------------------------------------


def test_wrong_tool_missing_expected():
    task = make_task(expected_tools=["python_analysis"], expected_answer_contains=["38681"])
    state = make_state(tool_calls=[], final_response="I don't know.")

    result = score_task(task, state, latency_seconds=1.0)

    assert result.failure_category == "wrong_tool"
    assert result.success is False


def test_unnecessary_tool_extra_call():
    task = make_task(expected_tools=[], expected_answer_contains=["cold"])
    tool_call = ToolCall(id="1", name="web_search", arguments={"query": "opposite of hot"})
    state = make_state(tool_calls=[tool_call], final_response="cold")

    result = score_task(task, state, latency_seconds=1.0)

    assert result.failure_category == "unnecessary_tool"
    assert result.success is False


def test_acceptable_extra_tools_not_flagged_unnecessary():
    task = make_task(
        expected_tools=["file_tool"], acceptable_extra_tools=["python_analysis"],
        expected_answer_contains=["101.06"],
    )
    calls = [
        ToolCall(id="1", name="file_tool", arguments={"path": "test_data.csv"}),
        ToolCall(id="2", name="python_analysis", arguments={"expression": "mean([1,2])"}),
    ]
    results = [
        ToolExecutionRecord(tool_call=calls[0], result_content="ok", success=True),
        ToolExecutionRecord(tool_call=calls[1], result_content="ok", success=True),
    ]
    state = make_state(tool_calls=calls, tool_results=results, final_response="101.06")

    result = score_task(task, state, latency_seconds=1.0)

    assert result.failure_category == "correct"


def test_tool_failure_unexpected():
    task = make_task(expected_tools=["file_tool"], expected_answer_contains=["5"])
    call = ToolCall(id="1", name="file_tool", arguments={"path": "test_data.csv"})
    record = ToolExecutionRecord(tool_call=call, result_content="Error: file not found", success=False, error="file not found")
    state = make_state(tool_calls=[call], tool_results=[record], final_response="Could not find the file.")

    result = score_task(task, state, latency_seconds=1.0)

    assert result.failure_category == "tool_failure"


# -- deliberate tool-failure tasks --------------------------------------------


def test_expect_tool_failure_graceful_handling_succeeds():
    task = make_task(expected_tools=["file_tool"], expect_tool_failure=True, open_ended=True)
    call = ToolCall(id="1", name="file_tool", arguments={"path": "missing.txt"})
    record = ToolExecutionRecord(tool_call=call, result_content="Error: not found", success=False, error="not found")
    state = make_state(tool_calls=[call], tool_results=[record], final_response="I couldn't find that file.")

    result = score_task(task, state, latency_seconds=1.0)

    assert result.failure_category == "not_evaluated"  # open-ended, but not a failure
    assert result.success is None


def test_expect_tool_failure_but_tool_actually_succeeded_is_a_failure():
    task = make_task(expected_tools=["file_tool"], expect_tool_failure=True, open_ended=True)
    call = ToolCall(id="1", name="file_tool", arguments={"path": "test_data.csv"})
    record = ToolExecutionRecord(tool_call=call, result_content="ok", success=True)
    state = make_state(tool_calls=[call], tool_results=[record], final_response="Here it is.")

    result = score_task(task, state, latency_seconds=1.0)

    assert result.failure_category == "tool_failure"
    assert result.success is False


def test_expect_tool_failure_blank_response_is_a_failure():
    task = make_task(expected_tools=["file_tool"], expect_tool_failure=True, open_ended=True)
    call = ToolCall(id="1", name="file_tool", arguments={"path": "missing.txt"})
    record = ToolExecutionRecord(tool_call=call, result_content="Error", success=False, error="not found")
    state = make_state(tool_calls=[call], tool_results=[record], final_response="")

    result = score_task(task, state, latency_seconds=1.0)

    assert result.failure_category == "tool_failure"


# -- memory: system-level vs. model-level ------------------------------------


def test_memory_failure_when_context_missing():
    task = make_task(requires_memory=True, expected_context_contains=["TestUser"], expected_answer_contains=["TestUser"])
    state = make_state(
        messages=[Message(role=Role.SYSTEM, content="sys"), Message(role=Role.USER, content="What is my name?")],
        final_response="I don't know your name.",
    )

    result = score_task(task, state, latency_seconds=1.0)

    assert result.failure_category == "memory_failure"


def test_context_failure_when_memory_present_but_model_wrong():
    task = make_task(requires_memory=True, expected_context_contains=["TestUser"], expected_answer_contains=["TestUser"])
    state = make_state(
        messages=[
            Message(role=Role.SYSTEM, content="sys"),
            Message(role=Role.USER, content="My name is TestUser."),
            Message(role=Role.USER, content="What is my name?"),
        ],
        final_response="I'm not sure what your name is.",
    )

    result = score_task(task, state, latency_seconds=1.0)

    assert result.failure_category == "context_failure"
    assert result.success is False


def test_memory_correct_and_answer_correct_is_success():
    task = make_task(requires_memory=True, expected_context_contains=["TestUser"], expected_answer_contains=["TestUser"])
    state = make_state(
        messages=[
            Message(role=Role.SYSTEM, content="sys"),
            Message(role=Role.USER, content="My name is TestUser."),
            Message(role=Role.USER, content="What is my name?"),
        ],
        final_response="Your name is TestUser.",
    )

    result = score_task(task, state, latency_seconds=1.0)

    assert result.failure_category == "correct"
    assert result.success is True


def test_memory_deletion_check_context_not_contains():
    task = make_task(requires_memory=True, expected_context_not_contains=["PELICAN"], open_ended=True)
    state = make_state(
        messages=[Message(role=Role.SYSTEM, content="sys"), Message(role=Role.USER, content="What is the code word?")],
        final_response="I don't have that information.",
    )

    result = score_task(task, state, latency_seconds=1.0)

    assert result.retrieval_details["memory_hit"] is True  # PELICAN correctly absent
    assert result.failure_category == "not_evaluated"


def test_memory_deletion_check_fails_if_content_leaked():
    task = make_task(requires_memory=True, expected_context_not_contains=["PELICAN"], open_ended=True)
    state = make_state(
        messages=[
            Message(role=Role.SYSTEM, content="sys"),
            Message(role=Role.SYSTEM, content="<relevant_long_term_memory>\n- (other) The code word is PELICAN.\n</relevant_long_term_memory>"),
        ],
        final_response="The code word is PELICAN.",
    )

    result = score_task(task, state, latency_seconds=1.0)

    assert result.retrieval_details["memory_hit"] is False
    assert result.failure_category == "memory_failure"


# -- RAG: system-level vs. model-level -----------------------------------------


def test_retrieval_failure_when_source_not_found():
    task = make_task(requires_rag=True, expected_source="rag_demo.md", expected_answer_contains=["R-454B"])
    state = make_state(final_response="I don't have that information.")  # retrieved_document_sources empty

    result = score_task(task, state, latency_seconds=1.0, retrieved_document_sources=[])

    assert result.failure_category == "retrieval_failure"


def test_rag_correct_retrieval_and_correct_answer():
    task = make_task(requires_rag=True, expected_source="rag_demo.md", expected_answer_contains=["R-454B"])
    state = make_state(final_response="The pipeline identified R-454B as the best candidate.")

    result = score_task(task, state, latency_seconds=1.0, retrieved_document_sources=["rag_demo.md"])

    assert result.failure_category == "correct"
    assert result.retrieval_details["retrieval_hit"] is True
    assert result.retrieval_details["retrieval_recall_at_1"] is True


def test_rag_correct_retrieval_but_model_wrong_answer_is_context_failure():
    task = make_task(requires_rag=True, expected_source="rag_demo.md", expected_answer_contains=["R-454B"])
    state = make_state(final_response="I could not determine the answer.")

    result = score_task(task, state, latency_seconds=1.0, retrieved_document_sources=["rag_demo.md"])

    assert result.failure_category == "context_failure"
    assert result.retrieval_details["retrieval_hit"] is True


def test_rag_recall_at_1_false_when_correct_source_not_first():
    task = make_task(requires_rag=True, expected_source="rag_demo.md", expected_answer_contains=["R-454B"])
    state = make_state(final_response="R-454B, per rag_demo.md")

    result = score_task(
        task, state, latency_seconds=1.0, retrieved_document_sources=["other.md", "rag_demo.md"]
    )

    assert result.retrieval_details["retrieval_hit"] is True
    assert result.retrieval_details["retrieval_recall_at_1"] is False


def test_rag_source_cited_check():
    task = make_task(requires_rag=True, expected_source="rag_demo.md", expected_answer_contains=["R-454B"])
    state = make_state(final_response="The answer is R-454B, according to rag_demo.md.")

    result = score_task(task, state, latency_seconds=1.0, retrieved_document_sources=["rag_demo.md"])

    assert result.retrieval_details["source_cited"] is True


def test_expect_no_retrieval_correct_when_nothing_retrieved():
    task = make_task(requires_rag=True, expect_no_retrieval=True, open_ended=True)
    state = make_state(final_response="I don't have information about that in my documents.")

    result = score_task(task, state, latency_seconds=1.0, retrieved_document_sources=[])

    assert result.retrieval_details["retrieval_hit"] is True  # "hit" = correctly retrieved nothing
    assert result.failure_category == "not_evaluated"


def test_expect_no_retrieval_fails_when_something_retrieved_anyway():
    task = make_task(requires_rag=True, expect_no_retrieval=True, open_ended=True)
    state = make_state(final_response="Something unrelated.")

    result = score_task(task, state, latency_seconds=1.0, retrieved_document_sources=["rag_demo.md"])

    assert result.retrieval_details["retrieval_hit"] is False
    assert result.failure_category == "retrieval_failure"


# -- system errors --------------------------------------------------------------


def test_system_error_status():
    task = make_task(expected_answer_contains=["anything"])
    state = make_state(status=AgentStatus.ERROR, errors=["connection refused"], final_response="error occurred")

    result = score_task(task, state, latency_seconds=1.0)

    assert result.failure_category == "system_error"
    assert result.success is False


def test_timeout_detected_from_error_text():
    task = make_task()
    state = make_state(status=AgentStatus.ERROR, errors=["request timed out after 120s"])

    result = score_task(task, state, latency_seconds=1.0)

    assert result.failure_category == "timeout"


def test_max_iterations_reached_is_system_error():
    task = make_task()
    state = make_state(status=AgentStatus.MAX_ITERATIONS_REACHED, errors=["Maximum iterations (5) reached"])

    result = score_task(task, state, latency_seconds=1.0)

    assert result.failure_category == "system_error"


# -- open-ended -------------------------------------------------------------------


def test_open_ended_not_evaluated():
    task = make_task(expected_tools=["web_search"], open_ended=True)
    call = ToolCall(id="1", name="web_search", arguments={"query": "x"})
    record = ToolExecutionRecord(tool_call=call, result_content="results", success=True)
    state = make_state(tool_calls=[call], tool_results=[record], final_response="Here's what I found.")

    result = score_task(task, state, latency_seconds=1.0)

    assert result.success is None
    assert result.failure_category == "not_evaluated"


def test_no_expected_answer_criteria_is_not_evaluated():
    task = make_task(expected_tools=[])  # no expected_answer_contains, not open_ended
    state = make_state(final_response="whatever")

    result = score_task(task, state, latency_seconds=1.0)

    assert result.success is None
    assert result.failure_category == "not_evaluated"


# -- result fields -----------------------------------------------------------------


def test_result_carries_diagnostic_fields():
    task = make_task(expected_tools=["python_analysis"], expected_answer_contains=["4"])
    call = ToolCall(id="1", name="python_analysis", arguments={"expression": "2+2"})
    record = ToolExecutionRecord(
        tool_call=call, result_content="4", success=True, metadata={"execution_seconds": 0.001}
    )
    state = make_state(
        tool_calls=[call], tool_results=[record], final_response="4",
        selected_tool_names=["python_analysis"], iteration=2, retrieval_latency_seconds=0.005,
    )

    result = score_task(task, state, latency_seconds=3.5)

    assert result.actual_tools == ["python_analysis"]
    assert result.tools_offered == ["python_analysis"]
    assert result.iterations == 2
    assert result.latency_seconds == 3.5
    assert result.retrieval_latency_seconds == 0.005
    assert result.tool_execution_details[0]["execution_seconds"] == 0.001
    assert result.status == "success"
