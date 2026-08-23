"""
Agent execution loop exercised with memory persistence and execution
logging wired in, using fully in-memory fakes (no SQLite, no Ollama).
"""

from app.core.agent import Agent
from app.core.interfaces import ModelResponse, Role, ToolCall
from app.core.state import AgentStatus
from app.models.router import ModelRouter
from app.tools.registry import ToolRegistry
from tests.fakes import DummyTool, FakeExecutionLogger, FakeLLMProvider, FakeMemoryStore


def make_agent(provider, memory_store=None, execution_logger=None, tools=None, **kwargs):
    router = ModelRouter(provider=provider, default_model="fake-model")
    registry = ToolRegistry()
    for tool in tools or []:
        registry.register(tool)
    return Agent(
        router=router,
        tool_registry=registry,
        memory_store=memory_store,
        execution_logger=execution_logger,
        **kwargs,
    )


def test_agent_uses_conversation_history():
    memory_store = FakeMemoryStore()
    session = memory_store.create_session()
    memory_store.add_message(session.id, "user", "My name is Alex.")
    memory_store.add_message(session.id, "assistant", "Nice to meet you, Alex.")

    provider = FakeLLMProvider(responses=[ModelResponse(content="Your name is Alex.", model="fake-model")])
    agent = make_agent(provider, memory_store=memory_store)

    state = agent.run("What is my name?", session_id=session.id)

    assert state.status == AgentStatus.SUCCESS
    assert state.final_response == "Your name is Alex."
    sent_messages = provider.calls[0]["messages"]
    assert any("My name is Alex." in m.content for m in sent_messages)


def test_agent_retrieves_relevant_long_term_memory():
    memory_store = FakeMemoryStore()
    memory_store.store_memory(
        "primary research project is computational refrigerant screening", "project", "cli_explicit"
    )

    provider = FakeLLMProvider(
        responses=[ModelResponse(content="Your project is refrigerant screening.", model="fake-model")]
    )
    agent = make_agent(provider, memory_store=memory_store)

    state = agent.run("What is my primary research project?")

    assert state.status == AgentStatus.SUCCESS
    sent_messages = provider.calls[0]["messages"]
    memory_messages = [m for m in sent_messages if "<relevant_long_term_memory>" in m.content]
    assert len(memory_messages) == 1
    assert "refrigerant" in memory_messages[0].content
    assert memory_messages[0].role == Role.SYSTEM


def test_agent_does_not_inject_memory_block_when_nothing_matches():
    memory_store = FakeMemoryStore()
    memory_store.store_memory("likes concise answers", "preference", "cli_explicit")

    provider = FakeLLMProvider(responses=[ModelResponse(content="Paris.", model="fake-model")])
    agent = make_agent(provider, memory_store=memory_store)

    agent.run("What is the capital of France?")

    sent_messages = provider.calls[0]["messages"]
    assert not any("<relevant_long_term_memory>" in m.content for m in sent_messages)


def test_agent_persists_final_interaction():
    memory_store = FakeMemoryStore()
    session = memory_store.create_session()
    provider = FakeLLMProvider(responses=[ModelResponse(content="84", model="fake-model")])
    agent = make_agent(provider, memory_store=memory_store)

    agent.run("What is 12 * 7?", session_id=session.id)

    stored = memory_store.get_recent_messages(session.id, limit=10)
    assert [(m.role, m.content) for m in stored] == [("user", "What is 12 * 7?"), ("assistant", "84")]


def test_agent_persists_tool_execution_and_run_log():
    tool_call = ToolCall(id="1", name="dummy_tool", arguments={})
    provider = FakeLLMProvider(
        responses=[
            ModelResponse(content="", model="fake-model", tool_calls=[tool_call]),
            ModelResponse(content="done", model="fake-model"),
        ]
    )
    exec_logger = FakeExecutionLogger()
    agent = make_agent(provider, execution_logger=exec_logger, tools=[DummyTool(name="dummy_tool")])

    agent.run("do the thing")

    assert len(exec_logger.tool_executions) == 1
    assert exec_logger.tool_executions[0].tool_name == "dummy_tool"
    assert exec_logger.tool_executions[0].success is True
    assert len(exec_logger.runs) == 1
    assert exec_logger.runs[0].status == "success"
    assert exec_logger.runs[0].tool_call_count == 1


def test_agent_logs_failed_run():
    exec_logger = FakeExecutionLogger()
    # Force max-iterations by always returning tool calls.
    tool_call = ToolCall(id="1", name="dummy_tool", arguments={})
    provider = FakeLLMProvider(
        responses=[ModelResponse(content="", model="fake-model", tool_calls=[tool_call]) for _ in range(2)]
    )
    agent = make_agent(provider, execution_logger=exec_logger, tools=[DummyTool(name="dummy_tool")], max_iterations=2)

    state = agent.run("loop forever")

    assert state.status == AgentStatus.MAX_ITERATIONS_REACHED
    assert exec_logger.runs[-1].status == "max_iterations_reached"
    assert exec_logger.runs[-1].errors


def test_agent_handles_memory_and_logger_database_failure_gracefully():
    memory_store = FakeMemoryStore(
        raise_on={"get_recent_messages", "add_message", "retrieve_memories", "store_memory"}
    )
    exec_logger = FakeExecutionLogger(raise_always=True)
    provider = FakeLLMProvider(responses=[ModelResponse(content="84", model="fake-model")])
    agent = make_agent(provider, memory_store=memory_store, execution_logger=exec_logger)

    state = agent.run("What is 12 * 7?", session_id="some-session")

    # The answer must still be produced correctly despite every
    # persistence call failing underneath it.
    assert state.status == AgentStatus.SUCCESS
    assert state.final_response == "84"


def test_remember_trigger_stores_memory_without_calling_llm():
    memory_store = FakeMemoryStore()
    provider = FakeLLMProvider(responses=[])  # would raise AssertionError if chat() were called

    agent = make_agent(provider, memory_store=memory_store)

    state = agent.run("Remember that my main project is refrigerant screening.")

    assert state.status == AgentStatus.SUCCESS
    assert "refrigerant screening" in state.final_response
    assert provider.calls == []  # no LLM call happened

    stored = memory_store.list_memories()
    assert len(stored) == 1
    assert "refrigerant screening" in stored[0].content
    assert stored[0].source == "nl_trigger"


def test_remember_trigger_does_nothing_without_memory_store():
    provider = FakeLLMProvider(responses=[ModelResponse(content="I can't remember things right now.", model="m")])
    agent = make_agent(provider, memory_store=None)

    state = agent.run("Remember that my project is X.")

    # No memory store configured -- falls through to a normal LLM call.
    assert len(provider.calls) == 1
    assert state.final_response == "I can't remember things right now."


# -- V1.2: deterministic identity/relationship resolution -------------------


def test_remember_trigger_classifies_identity_fact():
    memory_store = FakeMemoryStore()
    provider = FakeLLMProvider(responses=[])
    agent = make_agent(provider, memory_store=memory_store)

    agent.run("Remember that my name is Madan.")

    stored = memory_store.list_memories()
    assert len(stored) == 1
    assert stored[0].memory_type == "USER_IDENTITY"
    assert stored[0].structured_data["value"] == "Madan"
    assert stored[0].source == "nl_trigger"


def test_who_am_i_resolved_deterministically_without_calling_llm():
    memory_store = FakeMemoryStore()
    provider = FakeLLMProvider(responses=[])  # would raise if chat() were called
    agent = make_agent(provider, memory_store=memory_store)

    agent.run("Remember that my name is Madan.")
    state = agent.run("Who am I?")

    assert state.status == AgentStatus.SUCCESS
    assert state.final_response == "Your name is Madan."
    assert provider.calls == []


def test_reported_bug_fixed_end_to_end_through_agent():
    # The actual reported failure, reproduced through the real Agent
    # entry point: only the user's own identity is stored, then a
    # friend-name question is asked. Must never answer "Madan" and must
    # never even reach the LLM (which is what let the confusion happen
    # in the first place).
    memory_store = FakeMemoryStore()
    provider = FakeLLMProvider(responses=[])
    agent = make_agent(provider, memory_store=memory_store)

    agent.run("Remember that my name is Madan.")
    state = agent.run("What is my friend's name?")

    assert state.status == AgentStatus.SUCCESS
    assert "madan" not in state.final_response.lower()
    assert provider.calls == []


def test_adversarial_compound_remember_trigger_end_to_end():
    # V1.2.1: the exact adversarial compound input, through the
    # "Remember that ..." trigger, producing three structured records
    # and correct deterministic resolution for all three -- zero LLM
    # calls throughout.
    memory_store = FakeMemoryStore()
    provider = FakeLLMProvider(responses=[])
    agent = make_agent(provider, memory_store=memory_store)

    remember_state = agent.run("Remember that your name is X, my name is Y, my friend name is Z.")
    assert remember_state.status == AgentStatus.SUCCESS
    assert len(memory_store.list_memories()) == 3

    assert agent.run("What is my name?").final_response == "Your name is Y."
    assert agent.run("What is your name?").final_response == "You can call me X."
    assert agent.run("What is my friend's name?").final_response == "Your friend is Z."
    assert provider.calls == []


def test_friend_relationship_resolved_deterministically():
    memory_store = FakeMemoryStore()
    provider = FakeLLMProvider(responses=[])
    agent = make_agent(provider, memory_store=memory_store)

    agent.run("Remember that Rahil is my friend.")
    state = agent.run("What is my friend's name?")

    assert state.status == AgentStatus.SUCCESS
    assert state.final_response == "Your friend is Rahil."
    assert provider.calls == []


def test_unresolvable_identity_shaped_question_falls_through_to_llm():
    # No identity stored at all -- "Who am I?" can't be resolved
    # deterministically, so it must fall through to the normal LLM path
    # rather than silently answering nothing.
    memory_store = FakeMemoryStore()
    provider = FakeLLMProvider(responses=[ModelResponse(content="I don't know your name yet.", model="m")])
    agent = make_agent(provider, memory_store=memory_store)

    state = agent.run("Who am I?")

    assert state.status == AgentStatus.SUCCESS
    assert state.final_response == "I don't know your name yet."
    assert len(provider.calls) == 1


def test_unknown_person_query_still_falls_through_to_llm_honest_answer():
    # Item 8 through the real Agent: a genuinely unknown person must
    # still reach the LLM and get the existing honest "no information"
    # behavior -- the identity resolver must not intercept this at all.
    memory_store = FakeMemoryStore()
    memory_store.store_memory(
        "My name is Madan.", "identity", "cli_explicit",
        memory_type="USER_IDENTITY",
        structured_data={"subject": "user", "attribute": "name", "value": "Madan", "confidence": "high"},
    )
    provider = FakeLLMProvider(
        responses=[ModelResponse(content="I don't have any information about a person named Rahil.", model="m")]
    )
    agent = make_agent(provider, memory_store=memory_store)

    state = agent.run("Who is Rahil?")

    assert state.status == AgentStatus.SUCCESS
    assert "don't have any information" in state.final_response
    assert len(provider.calls) == 1


def test_conversation_history_respects_configured_limit():
    memory_store = FakeMemoryStore()
    session = memory_store.create_session()
    for i in range(20):
        memory_store.add_message(session.id, "user" if i % 2 == 0 else "assistant", f"turn {i}")

    provider = FakeLLMProvider(responses=[ModelResponse(content="ok", model="fake-model")])
    agent = make_agent(provider, memory_store=memory_store, max_conversation_messages=4)

    agent.run("new question", session_id=session.id)

    sent_messages = provider.calls[0]["messages"]
    history_messages = [m for m in sent_messages if m.content.startswith("turn ")]
    assert len(history_messages) == 4
    assert history_messages[0].content == "turn 16"  # most recent 4, chronological
