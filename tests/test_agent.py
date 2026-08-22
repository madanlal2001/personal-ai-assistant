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
