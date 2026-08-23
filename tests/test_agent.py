import json

from app.core.agent import DEFAULT_MAX_ITERATIONS, Agent
from app.core.interfaces import ModelResponse, ToolCall
from app.core.state import AgentStatus
from app.models.base import ModelProviderError
from app.models.router import ModelRouter
from app.tools.base import ToolResult
from app.tools.registry import ToolRegistry
from tests.fakes import DummyTool, FakeLLMProvider


def make_agent(provider, tools=None, max_iterations=DEFAULT_MAX_ITERATIONS):
    router = ModelRouter(provider=provider, default_model="fake-model")
    registry = ToolRegistry()
    for tool in tools or []:
        registry.register(tool)
    agent = Agent(router=router, tool_registry=registry, max_iterations=max_iterations)
    return agent, registry


def test_default_max_iterations_is_conservative():
    assert DEFAULT_MAX_ITERATIONS == 5


def test_agent_handles_direct_final_answer():
    provider = FakeLLMProvider(responses=[ModelResponse(content="84", model="fake-model")])
    agent, _ = make_agent(provider)

    state = agent.run("What is 12 * 7?")

    assert state.status == AgentStatus.SUCCESS
    assert state.final_response == "84"
    assert state.iteration == 1
    assert state.tool_calls == []


def test_agent_executes_one_tool_then_final_answer():
    tool_call = ToolCall(id="1", name="dummy_tool", arguments={"x": 1})
    provider = FakeLLMProvider(
        responses=[
            ModelResponse(content="", model="fake-model", tool_calls=[tool_call]),
            ModelResponse(content="final answer", model="fake-model"),
        ]
    )
    dummy = DummyTool(name="dummy_tool", result=ToolResult(success=True, output="tool output"))
    agent, _ = make_agent(provider, tools=[dummy])

    state = agent.run("do the thing")

    assert state.status == AgentStatus.SUCCESS
    assert state.final_response == "final answer"
    assert state.iteration == 2
    assert len(state.tool_calls) == 1
    assert state.tool_results[0].success is True
    assert state.tool_results[0].result_content == "tool output"
    assert dummy.received_arguments == [{"x": 1}]


def test_agent_executes_multiple_sequential_tool_calls():
    calls = [
        ToolCall(id="1", name="tool_a", arguments={}),
        ToolCall(id="2", name="tool_b", arguments={}),
    ]
    provider = FakeLLMProvider(
        responses=[
            ModelResponse(content="", model="fake-model", tool_calls=calls),
            ModelResponse(content="done", model="fake-model"),
        ]
    )
    tool_a = DummyTool(name="tool_a", result=ToolResult(success=True, output="result a"))
    tool_b = DummyTool(name="tool_b", result=ToolResult(success=True, output="result b"))
    agent, _ = make_agent(provider, tools=[tool_a, tool_b])

    state = agent.run("do two things")

    assert state.status == AgentStatus.SUCCESS
    assert state.final_response == "done"
    assert state.iteration == 2
    assert [tc.name for tc in state.tool_calls] == ["tool_a", "tool_b"]
    assert [r.result_content for r in state.tool_results] == ["result a", "result b"]


def test_agent_handles_unknown_tool_without_crashing():
    tool_call = ToolCall(id="1", name="missing_tool", arguments={})
    provider = FakeLLMProvider(
        responses=[
            ModelResponse(content="", model="fake-model", tool_calls=[tool_call]),
            ModelResponse(content="fallback answer", model="fake-model"),
        ]
    )
    agent, _ = make_agent(provider, tools=[])  # nothing registered

    state = agent.run("call a tool that doesn't exist")

    assert state.status == AgentStatus.SUCCESS
    assert state.final_response == "fallback answer"
    assert state.tool_results[0].success is False
    assert "missing_tool" in state.tool_results[0].error
    assert any("missing_tool" in e for e in state.errors)


def test_agent_handles_tool_execution_failure():
    tool_call = ToolCall(id="1", name="dummy_tool", arguments={})
    provider = FakeLLMProvider(
        responses=[
            ModelResponse(content="", model="fake-model", tool_calls=[tool_call]),
            ModelResponse(content="recovered answer", model="fake-model"),
        ]
    )
    dummy = DummyTool(name="dummy_tool", raises=RuntimeError("boom"))
    agent, _ = make_agent(provider, tools=[dummy])

    state = agent.run("trigger a failing tool")

    assert state.status == AgentStatus.SUCCESS  # agent recovers and keeps going
    assert state.final_response == "recovered answer"
    assert state.tool_results[0].success is False
    assert "boom" in state.tool_results[0].error
    assert any("boom" in e for e in state.errors)


def test_agent_stops_at_max_iterations():
    tool_call = ToolCall(id="1", name="dummy_tool", arguments={})
    # Provider always wants to call a tool and never gives a final answer.
    responses = [
        ModelResponse(content="", model="fake-model", tool_calls=[tool_call]) for _ in range(3)
    ]
    provider = FakeLLMProvider(responses=responses)
    dummy = DummyTool(name="dummy_tool", result=ToolResult(success=True, output="ok"))
    agent, _ = make_agent(provider, tools=[dummy], max_iterations=3)

    state = agent.run("loop forever if you can")

    assert state.status == AgentStatus.MAX_ITERATIONS_REACHED
    assert state.iteration == 3
    assert len(provider.calls) == 3
    assert any("Maximum iterations" in e for e in state.errors)
    assert state.final_response is not None


def test_agent_handles_provider_failure():
    provider = FakeLLMProvider(raise_error=ModelProviderError("connection refused"))
    agent, _ = make_agent(provider)

    state = agent.run("anything")

    assert state.status == AgentStatus.ERROR
    assert "connection refused" in state.errors[0]
    assert state.final_response is not None


def test_agent_corrects_hallucinated_tool_claim_when_no_tool_ran():
    # Reproduces a2_direct_reasoning_antonym (docs/evaluation.md):
    # actual_tools=[], yet the response referenced search results that
    # never happened.
    provider = FakeLLMProvider(
        responses=[
            ModelResponse(
                content="None of the web search results provide the answer.",
                model="fake-model",
            ),
            ModelResponse(content="The opposite of hot is cold.", model="fake-model"),
        ]
    )
    agent, _ = make_agent(provider)

    state = agent.run("What is the opposite of hot?")

    assert state.status == AgentStatus.SUCCESS
    assert state.final_response == "The opposite of hot is cold."
    assert "web search" not in state.final_response.lower()
    assert state.tool_calls == []
    assert len(provider.calls) == 2  # one corrective regeneration, no more


def test_agent_correction_is_bounded_to_one_attempt():
    # Model repeats the claim even after correction -- must not loop
    # forever; the second (still-flawed) response is accepted as final.
    provider = FakeLLMProvider(
        responses=[
            ModelResponse(content="I searched the web and found nothing.", model="fake-model"),
            ModelResponse(content="I searched the web again and found nothing.", model="fake-model"),
        ]
    )
    agent, _ = make_agent(provider)

    state = agent.run("What is the opposite of hot?")

    assert state.status == AgentStatus.SUCCESS
    assert state.final_response == "I searched the web again and found nothing."
    assert len(provider.calls) == 2  # exactly one corrective attempt, not unbounded


def test_agent_does_not_correct_when_real_tool_actually_ran():
    # A real web_search execution occurred -- mentioning "search results"
    # afterward is legitimate and must not trigger correction.
    tool_call = ToolCall(id="1", name="web_search", arguments={"query": "opposite of hot"})
    provider = FakeLLMProvider(
        responses=[
            ModelResponse(content="", model="fake-model", tool_calls=[tool_call]),
            ModelResponse(content="Based on the web search results, the opposite of hot is cold.", model="fake-model"),
        ]
    )
    dummy = DummyTool(name="web_search", result=ToolResult(success=True, output="1. cold (example.com)"))
    agent, _ = make_agent(provider, tools=[dummy])

    state = agent.run("What is the opposite of hot?")

    assert state.status == AgentStatus.SUCCESS
    assert "web search results" in state.final_response.lower()
    assert len(provider.calls) == 2  # tool call + final answer, no correction pass added
    assert len(state.tool_calls) == 1


def test_agent_final_answer_without_claim_is_unaffected():
    provider = FakeLLMProvider(responses=[ModelResponse(content="The opposite of hot is cold.", model="fake-model")])
    agent, _ = make_agent(provider)

    state = agent.run("What is the opposite of hot?")

    assert state.status == AgentStatus.SUCCESS
    assert state.final_response == "The opposite of hot is cold."
    assert len(provider.calls) == 1


# -- V1.1 corrective pass: dynamic tool availability (fix 1) ----------------


def test_agent_dynamic_tool_availability_multi_step_file_then_calculation():
    # End-to-end reproduction of i2_multi_step_min_then_multiply: file_tool
    # must be the ONLY tool offered on iteration 1, and python_analysis
    # must become available only after file_tool actually succeeded.
    file_call = ToolCall(id="1", name="file_tool", arguments={"path": "test_data.csv"})
    calc_call = ToolCall(id="2", name="python_analysis", arguments={"expression": "12.5 * 2"})
    provider = FakeLLMProvider(
        responses=[
            ModelResponse(content="", model="fake-model", tool_calls=[file_call]),
            ModelResponse(content="", model="fake-model", tool_calls=[calc_call]),
            ModelResponse(content="The minimum Tc is 12.5; doubled, that's 25.0.", model="fake-model"),
        ]
    )
    file_tool = DummyTool(name="file_tool", result=ToolResult(success=True, output='{"min_Tc": 12.5}'))
    calc_tool = DummyTool(name="python_analysis", result=ToolResult(success=True, output="25.0"))
    agent, _ = make_agent(provider, tools=[file_tool, calc_tool])

    state = agent.run("What is the minimum value of column Tc in test_data.csv, then multiply it by 2?")

    assert state.status == AgentStatus.SUCCESS
    assert [tc.name for tc in state.tool_calls] == ["file_tool", "python_analysis"]
    assert "25.0" in state.final_response or "25" in state.final_response

    iteration_1_tools = {ts.name for ts in (provider.calls[0]["tools"] or [])}
    iteration_2_tools = {ts.name for ts in (provider.calls[1]["tools"] or [])}
    assert iteration_1_tools == {"file_tool"}
    assert iteration_2_tools == {"file_tool", "python_analysis"}


def test_agent_pure_arithmetic_still_offers_only_python_analysis():
    provider = FakeLLMProvider(responses=[ModelResponse(content="38681", model="fake-model")])
    python_tool = DummyTool(name="python_analysis", result=ToolResult(success=True, output="38681"))
    file_tool = DummyTool(name="file_tool", result=ToolResult(success=True, output="n/a"))
    agent, _ = make_agent(provider, tools=[python_tool, file_tool])

    state = agent.run("What is 823 * 47?")

    assert state.status == AgentStatus.SUCCESS
    offered = {ts.name for ts in (provider.calls[0]["tools"] or [])}
    assert offered == {"python_analysis"}


# -- V1.1 corrective pass: RAG authority (fix 2) -----------------------------


def test_agent_rag_authoritative_content_produces_zero_tool_calls():
    from app.rag.base import Chunk, DocumentMetadata, RetrievedChunk
    from tests.fakes import FakeRetriever

    chunk = Chunk(
        chunk_id="doc1:1", document_id="doc1",
        text="Page 2: The project lead mentioned here is Maya.", chunk_index=1, page_number=2,
    )
    document = DocumentMetadata(
        document_id="doc1", filename="rag_demo_paper.pdf", path="rag_demo_paper.pdf",
        file_type="pdf", ingestion_timestamp="t", content_hash="h", page_count=3,
    )
    retriever = FakeRetriever(chunks=[RetrievedChunk(chunk=chunk, document=document, score=0.7)])

    provider = FakeLLMProvider(
        responses=[
            ModelResponse(
                content="The project lead mentioned on page 2 is Maya.\n\nSource: rag_demo_paper.pdf, page 2",
                model="fake-model",
            )
        ]
    )
    router = ModelRouter(provider=provider, default_model="fake-model")
    registry = ToolRegistry()
    registry.register(DummyTool(name="file_tool", result=ToolResult(success=True, output="n/a")))
    registry.register(DummyTool(name="web_search", result=ToolResult(success=True, output="n/a")))
    agent = Agent(router=router, tool_registry=registry, retriever=retriever)

    state = agent.run("Who is the project lead mentioned on page 2 of the PDF?")

    assert state.status == AgentStatus.SUCCESS
    assert state.tool_calls == []
    assert provider.calls[0]["tools"] is None
    assert "Maya" in state.final_response
    assert "Source: rag_demo_paper.pdf" in state.final_response


def test_agent_preserves_state_correctly():
    provider = FakeLLMProvider(responses=[ModelResponse(content="ok", model="fake-model")])
    agent, _ = make_agent(provider)

    state = agent.run("hello")

    assert state.request == "hello"
    assert state.selected_model == "fake-model"
    assert state.selected_provider == "FakeLLMProvider"
    roles = [m.role.value for m in state.messages]
    assert roles == ["system", "user", "assistant"]
    assert state.messages[1].content == "hello"
    assert state.messages[-1].content == "ok"

    # Must be serializable for logging/future persistence.
    serialized = json.dumps(state.to_dict())
    assert "hello" in serialized
