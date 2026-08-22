"""
Phase 6: AgentState gained diagnostic fields (selected_tool_names,
included_memory_ids, included_chunk_ids, included_history_count,
retrieval_latency_seconds) so a caller (the evaluation framework) can
tell "the system retrieved/offered the right thing" apart from "the
model used it correctly." These tests confirm the fields are populated
correctly -- the evaluation framework's scoring logic depends on them
being accurate.
"""

from app.core.agent import Agent
from app.core.interfaces import ModelResponse
from app.models.router import ModelRouter
from app.rag.base import Chunk, DocumentMetadata, RetrievedChunk
from app.tools.registry import ToolRegistry
from tests.fakes import FakeLLMProvider, FakeMemoryStore, FakeRetriever


def make_agent(provider, memory_store=None, retriever=None, **kwargs):
    router = ModelRouter(provider=provider, default_model="fake-model")
    registry = ToolRegistry()
    return Agent(router=router, tool_registry=registry, memory_store=memory_store, retriever=retriever, **kwargs)


def test_included_memory_ids_populated():
    memory_store = FakeMemoryStore()
    memory_store.store_memory("favorite color is teal", "preference", "cli_explicit")
    provider = FakeLLMProvider(responses=[ModelResponse(content="teal", model="fake-model")])
    agent = make_agent(provider, memory_store=memory_store)

    state = agent.run("What is my favorite color?")

    assert state.included_memory_ids == [1]


def test_included_memory_ids_empty_when_nothing_matches():
    memory_store = FakeMemoryStore()
    memory_store.store_memory("unrelated fact", "other", "cli_explicit")
    provider = FakeLLMProvider(responses=[ModelResponse(content="hi", model="fake-model")])
    agent = make_agent(provider, memory_store=memory_store)

    state = agent.run("hello there")

    assert state.included_memory_ids == []


def test_included_chunk_ids_populated():
    document = DocumentMetadata(
        document_id="doc1", filename="notes.md", path="notes.md", file_type="md",
        ingestion_timestamp="2026-01-01T00:00:00", content_hash="h",
    )
    chunk = RetrievedChunk(
        chunk=Chunk(chunk_id="doc1:0", document_id="doc1", text="relevant text", chunk_index=0),
        document=document, score=0.9,
    )
    retriever = FakeRetriever(chunks=[chunk])
    provider = FakeLLMProvider(responses=[ModelResponse(content="answer", model="fake-model")])
    agent = make_agent(provider, retriever=retriever)

    state = agent.run("some RAG question")

    assert state.included_chunk_ids == ["doc1:0"]


def test_retrieval_latency_recorded_when_retriever_configured():
    retriever = FakeRetriever(chunks=[])
    provider = FakeLLMProvider(responses=[ModelResponse(content="answer", model="fake-model")])
    agent = make_agent(provider, retriever=retriever)

    state = agent.run("some question")

    assert state.retrieval_latency_seconds is not None
    assert state.retrieval_latency_seconds >= 0


def test_retrieval_latency_none_when_no_retriever():
    provider = FakeLLMProvider(responses=[ModelResponse(content="answer", model="fake-model")])
    agent = make_agent(provider, retriever=None)

    state = agent.run("some question")

    assert state.retrieval_latency_seconds is None


def test_selected_tool_names_reflects_offered_tools():
    from tests.fakes import DummyTool

    provider = FakeLLMProvider(responses=[ModelResponse(content="hi", model="fake-model")])
    router = ModelRouter(provider=provider, default_model="fake-model")
    registry = ToolRegistry()
    registry.register(DummyTool(name="dummy_tool"))
    agent = Agent(router=router, tool_registry=registry)

    state = agent.run("hello")

    assert state.selected_tool_names == ["dummy_tool"]  # unrecognized tool names are always offered


def test_included_history_count_reflects_selected_history():
    memory_store = FakeMemoryStore()
    session = memory_store.create_session()
    memory_store.add_message(session.id, "user", "My name is Alex.")
    memory_store.add_message(session.id, "assistant", "Nice to meet you.")
    provider = FakeLLMProvider(responses=[ModelResponse(content="Alex", model="fake-model")])
    agent = make_agent(provider, memory_store=memory_store)

    state = agent.run("What is my name?", session_id=session.id)

    assert state.included_history_count == 2
