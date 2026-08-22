"""
Agent execution loop exercised against the real Phase 3 tools (PythonTool,
FileTool), with a fake LLM provider standing in for Ollama. Confirms the
tools are wired correctly through ToolRegistry/Agent, and that argument
validation and tool failures are handled the way Agent-level tests in
test_agent.py already establish generically with DummyTool.
"""

from app.core.agent import Agent
from app.core.interfaces import ModelResponse, ToolCall
from app.core.state import AgentStatus
from app.models.router import ModelRouter
from app.tools.builtin.file_tool import FileTool
from app.tools.builtin.python_tool import PythonTool
from app.tools.registry import ToolRegistry
from tests.fakes import FakeLLMProvider


def make_agent(provider, tools):
    router = ModelRouter(provider=provider, default_model="fake-model")
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    return Agent(router=router, tool_registry=registry)


def test_agent_direct_answer_no_tools_needed():
    provider = FakeLLMProvider(responses=[ModelResponse(content="Hello!", model="fake-model")])
    agent = make_agent(provider, tools=[PythonTool(), FileTool()])

    state = agent.run("Hi there")

    assert state.status == AgentStatus.SUCCESS
    assert state.final_response == "Hello!"
    assert state.tool_calls == []


def test_agent_uses_real_python_tool():
    tool_call = ToolCall(id="1", name="python_analysis", arguments={"expression": "823 * 47"})
    provider = FakeLLMProvider(
        responses=[
            ModelResponse(content="", model="fake-model", tool_calls=[tool_call]),
            ModelResponse(content="823 times 47 is 38681.", model="fake-model"),
        ]
    )
    agent = make_agent(provider, tools=[PythonTool()])

    state = agent.run("What is 823 * 47?")

    assert state.status == AgentStatus.SUCCESS
    assert state.tool_results[0].success is True
    assert state.tool_results[0].result_content == "38681"
    assert state.final_response == "823 times 47 is 38681."


def test_agent_uses_real_file_tool(tmp_path):
    (tmp_path / "test_data.csv").write_text("id,value\n1,10\n2,20\n3,30\n", encoding="utf-8")

    tool_call = ToolCall(id="1", name="file_tool", arguments={"path": "test_data.csv", "action": "analyze"})
    provider = FakeLLMProvider(
        responses=[
            ModelResponse(content="", model="fake-model", tool_calls=[tool_call]),
            ModelResponse(content="The average of value is 20.", model="fake-model"),
        ]
    )
    agent = make_agent(provider, tools=[FileTool(base_dir=tmp_path)])

    state = agent.run("Analyze test_data.csv and tell me the average of column value.")

    assert state.status == AgentStatus.SUCCESS
    assert state.tool_results[0].success is True
    assert "20" in state.tool_results[0].result_content
    assert state.final_response == "The average of value is 20."


def test_agent_recovers_from_real_tool_failure():
    tool_call = ToolCall(id="1", name="python_analysis", arguments={"expression": "1 / 0"})
    provider = FakeLLMProvider(
        responses=[
            ModelResponse(content="", model="fake-model", tool_calls=[tool_call]),
            ModelResponse(content="That calculation is undefined (division by zero).", model="fake-model"),
        ]
    )
    agent = make_agent(provider, tools=[PythonTool()])

    state = agent.run("What is 1 divided by 0?")

    assert state.status == AgentStatus.SUCCESS
    assert state.tool_results[0].success is False
    assert "division by zero" in state.tool_results[0].error
    assert state.final_response == "That calculation is undefined (division by zero)."


def test_agent_uses_multiple_real_tools_in_sequence(tmp_path):
    (tmp_path / "notes.md").write_text("The answer is 42.\n", encoding="utf-8")

    file_call = ToolCall(id="1", name="file_tool", arguments={"path": "notes.md", "action": "read"})
    python_call = ToolCall(id="2", name="python_analysis", arguments={"expression": "42 * 2"})
    provider = FakeLLMProvider(
        responses=[
            ModelResponse(content="", model="fake-model", tool_calls=[file_call]),
            ModelResponse(content="", model="fake-model", tool_calls=[python_call]),
            ModelResponse(content="The note says 42, and doubled that is 84.", model="fake-model"),
        ]
    )
    agent = make_agent(provider, tools=[FileTool(base_dir=tmp_path), PythonTool()])

    state = agent.run("Read notes.md, then double whatever number it mentions.")

    assert state.status == AgentStatus.SUCCESS
    assert state.iteration == 3
    assert [tc.name for tc in state.tool_calls] == ["file_tool", "python_analysis"]
    assert state.tool_results[1].result_content == "84"


def test_agent_rejects_malformed_tool_arguments_before_execution():
    # file_tool requires 'path' -- omit it entirely.
    tool_call = ToolCall(id="1", name="file_tool", arguments={"action": "analyze"})
    provider = FakeLLMProvider(
        responses=[
            ModelResponse(content="", model="fake-model", tool_calls=[tool_call]),
            ModelResponse(content="I need a filename to analyze.", model="fake-model"),
        ]
    )
    agent = make_agent(provider, tools=[FileTool()])

    state = agent.run("Analyze the file.")

    assert state.status == AgentStatus.SUCCESS
    assert state.tool_results[0].success is False
    assert "missing required argument" in state.tool_results[0].error
