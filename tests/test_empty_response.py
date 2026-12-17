"""Regression tests: qwen2.5:7b sometimes produced a tool call Ollama could
not parse, which arrived as no text and no call and was shown as a blank
but "successful" answer."""
from app.core.agent import Agent
from app.core.interfaces import ModelResponse, ToolCall
from app.core.state import AgentStatus
from app.models.router import ModelRouter
from app.tools.builtin.python_tool import PythonTool
from app.tools.registry import ToolRegistry
from tests.fakes import FakeMemoryStore


class ScriptedProvider:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts = []

    def chat(self, messages, *, model=None, tools=None, **kwargs):
        self.prompts.append([m.content for m in messages])
        return self.responses.pop(0)


def reply(text="", *calls):
    return ModelResponse(content=text, model="fake", tool_calls=list(calls))


def run(provider, question="What is 2 + 2?"):
    store = FakeMemoryStore()
    session = store.create_session().id
    store.add_message(session, "user", "OLD QUESTION")
    store.add_message(session, "assistant", "OLD ANSWER")
    registry = ToolRegistry()
    registry.register(PythonTool())
    return Agent(ModelRouter(provider, "fake"), registry, memory_store=store).run(question, session_id=session)


def test_empty_reply_is_retried_without_history():
    provider = ScriptedProvider(reply(" \n"), reply("It is 4."))
    state = run(provider)
    assert state.status == AgentStatus.SUCCESS and state.final_response == "It is 4."
    assert "OLD ANSWER" in provider.prompts[0]
    assert "OLD ANSWER" not in provider.prompts[1]
    assert provider.prompts[1][-1] == "What is 2 + 2?"


def test_tool_results_survive_the_retry():
    call = ToolCall(id="1", name="python_analysis", arguments={"expression": "2 + 2"})
    provider = ScriptedProvider(reply("", call), reply(""), reply("It is 4."))
    state = run(provider)
    assert state.final_response == "It is 4."
    assert "OLD ANSWER" not in provider.prompts[2]
    assert "4" in provider.prompts[2][-1]


def test_empty_twice_is_an_error_not_a_blank_success():
    provider = ScriptedProvider(reply(), reply())
    state = run(provider)
    assert state.status == AgentStatus.ERROR
    assert "empty answer" in state.final_response
    assert len(provider.prompts) == 2
