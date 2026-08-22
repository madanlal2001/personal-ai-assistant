"""
Agent execution loop exercised with a Retriever wired in, using
FakeRetriever (no FAISS/embeddings/Ollama needed).
"""

from app.core.agent import Agent
from app.core.interfaces import ModelResponse
from app.core.state import AgentStatus
from app.models.router import ModelRouter
from app.rag.base import Chunk, DocumentMetadata, RetrievedChunk
from app.tools.registry import ToolRegistry
from tests.fakes import FakeLLMProvider, FakeRetriever


def make_agent(provider, retriever=None, **kwargs):
    router = ModelRouter(provider=provider, default_model="fake-model")
    registry = ToolRegistry()
    return Agent(router=router, tool_registry=registry, retriever=retriever, **kwargs)


def make_chunk(text: str, filename: str = "notes.md") -> RetrievedChunk:
    document = DocumentMetadata(
        document_id="doc1", filename=filename, path=filename, file_type="md",
        ingestion_timestamp="2026-01-01T00:00:00", content_hash="h",
    )
    return RetrievedChunk(chunk=Chunk(chunk_id="doc1:0", document_id="doc1", text=text, chunk_index=0), document=document, score=0.9)


def test_agent_uses_retrieved_chunks_for_rag_question():
    chunk = make_chunk("The secret launch code is ZEBRA-7719.")
    retriever = FakeRetriever(chunks=[chunk])
    provider = FakeLLMProvider(
        responses=[ModelResponse(content="The secret launch code is ZEBRA-7719 (Source: notes.md).", model="fake-model")]
    )
    agent = make_agent(provider, retriever=retriever)

    state = agent.run("What is the secret launch code?")

    assert state.status == AgentStatus.SUCCESS
    assert "ZEBRA-7719" in state.final_response
    sent_messages = provider.calls[0]["messages"]
    assert any("<retrieved_documents>" in m.content for m in sent_messages)
    assert retriever.calls == [("What is the secret launch code?", 4)]  # DEFAULT_MAX_RAG_CHUNKS


def test_agent_non_rag_question_still_calls_retriever_but_gets_no_relevant_chunks():
    # Retriever configured but returns nothing -- simulates the real
    # threshold-based "irrelevant query" behavior without needing FAISS.
    retriever = FakeRetriever(chunks=[])
    provider = FakeLLMProvider(responses=[ModelResponse(content="84", model="fake-model")])
    agent = make_agent(provider, retriever=retriever)

    state = agent.run("What is 12 * 7?")

    assert state.status == AgentStatus.SUCCESS
    assert state.final_response == "84"
    sent_messages = provider.calls[0]["messages"]
    assert not any("<retrieved_documents>" in m.content for m in sent_messages)


def test_agent_works_without_any_retriever_configured():
    provider = FakeLLMProvider(responses=[ModelResponse(content="Hello!", model="fake-model")])
    agent = make_agent(provider, retriever=None)

    state = agent.run("Hi there")

    assert state.status == AgentStatus.SUCCESS
    assert state.final_response == "Hello!"


def test_agent_handles_retrieval_failure_gracefully():
    retriever = FakeRetriever(raise_error=RuntimeError("index corrupted"))
    provider = FakeLLMProvider(responses=[ModelResponse(content="I can still help.", model="fake-model")])
    agent = make_agent(provider, retriever=retriever)

    state = agent.run("What does the document say?")

    # Retrieval failure must degrade to "no RAG context this turn," not a crash.
    assert state.status == AgentStatus.SUCCESS
    assert state.final_response == "I can still help."
    sent_messages = provider.calls[0]["messages"]
    assert not any("<retrieved_documents>" in m.content for m in sent_messages)


def test_max_rag_chunks_configurable_and_passed_to_retriever():
    retriever = FakeRetriever(chunks=[make_chunk("x")])
    provider = FakeLLMProvider(responses=[ModelResponse(content="ok", model="fake-model")])
    agent = make_agent(provider, retriever=retriever, max_rag_chunks=2)

    agent.run("some query")

    assert retriever.calls == [("some query", 2)]
