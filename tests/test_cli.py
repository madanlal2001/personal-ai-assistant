"""
Tests for the CLI's testable pure-function helpers (session resume,
/history, /memory command handling). These operate on the MemoryStore
interface, so a FakeMemoryStore stands in -- no SQLite, no Ollama.
run_chat_loop() itself is a thin REPL wrapper around these and is
exercised for real in the manual end-to-end CLI session, not here.
"""

from app.config import Settings
from app.main import (
    _handle_memory_command,
    _handle_natural_language_status_query,
    _print_history,
    _resume_or_create_session,
)
from tests.fakes import FakeMemoryStore


def make_settings(**overrides) -> Settings:
    defaults = dict(
        ollama_host="http://127.0.0.1:11434", ollama_model="qwen2.5:3b-instruct",
        ollama_timeout_seconds=120.0, sqlite_db_path="data/assistant.db",
        max_conversation_messages=12, max_memory_results=5, max_tools_in_context=5,
        max_tool_description_chars=600, max_tool_result_chars=6000,
        documents_dir="data/documents", embedding_model="all-MiniLM-L6-v2",
        rag_index_path="data/vector_store/faiss.index", rag_chunk_size=800,
        rag_chunk_overlap=100, rag_top_k=4, rag_score_threshold=0.3,
        rag_max_document_size_bytes=10_000_000,
    )
    defaults.update(overrides)
    return Settings(**defaults)


def test_resume_or_create_session_creates_new_when_marker_missing(tmp_path, monkeypatch):
    marker = tmp_path / ".last_session_id"
    monkeypatch.setattr("app.main.LAST_SESSION_MARKER", marker)
    store = FakeMemoryStore()

    session_id = _resume_or_create_session(store)

    assert store.get_session(session_id) is not None
    assert marker.read_text(encoding="utf-8").strip() == session_id


def test_resume_or_create_session_resumes_when_marker_valid(tmp_path, monkeypatch):
    marker = tmp_path / ".last_session_id"
    monkeypatch.setattr("app.main.LAST_SESSION_MARKER", marker)
    store = FakeMemoryStore()
    existing = store.create_session()
    marker.write_text(existing.id, encoding="utf-8")

    session_id = _resume_or_create_session(store)

    assert session_id == existing.id


def test_resume_or_create_session_ignores_stale_marker(tmp_path, monkeypatch):
    marker = tmp_path / ".last_session_id"
    monkeypatch.setattr("app.main.LAST_SESSION_MARKER", marker)
    marker.write_text("session-that-does-not-exist", encoding="utf-8")
    store = FakeMemoryStore()

    session_id = _resume_or_create_session(store)

    assert session_id != "session-that-does-not-exist"
    assert store.get_session(session_id) is not None


def test_print_history_shows_messages(capsys):
    store = FakeMemoryStore()
    session = store.create_session()
    store.add_message(session.id, "user", "hi")
    store.add_message(session.id, "assistant", "hello")

    _print_history(store, session.id, limit=10)

    out = capsys.readouterr().out
    assert "[user] hi" in out
    assert "[assistant] hello" in out


def test_print_history_empty_session(capsys):
    store = FakeMemoryStore()
    session = store.create_session()

    _print_history(store, session.id, limit=10)

    assert "no messages" in capsys.readouterr().out


def test_memory_add_command(capsys):
    store = FakeMemoryStore()

    _handle_memory_command(store, "add I prefer concise answers")

    out = capsys.readouterr().out
    assert "Saved memory #1" in out
    assert store.list_memories()[0].content == "I prefer concise answers"


def test_memory_list_command(capsys):
    store = FakeMemoryStore()
    store.store_memory("fact one", "other", "cli_explicit")
    store.store_memory("fact two", "other", "cli_explicit")

    _handle_memory_command(store, "list")

    out = capsys.readouterr().out
    assert "fact one" in out
    assert "fact two" in out


def test_memory_list_command_empty(capsys):
    store = FakeMemoryStore()

    _handle_memory_command(store, "list")

    assert "no long-term memories" in capsys.readouterr().out


def test_memory_delete_command(capsys):
    store = FakeMemoryStore()
    record = store.store_memory("temporary", "other", "cli_explicit")

    _handle_memory_command(store, f"delete {record.id}")

    out = capsys.readouterr().out
    assert f"Deleted memory #{record.id}" in out
    assert store.list_memories() == []


def test_memory_delete_command_accepts_hash_prefix(capsys):
    # Item 15: /memory list always displays ids as "#N", but delete
    # only accepted the bare digit -- a real reported UX inconsistency.
    store = FakeMemoryStore()
    record = store.store_memory("temporary", "other", "cli_explicit")

    _handle_memory_command(store, f"delete #{record.id}")

    out = capsys.readouterr().out
    assert f"Deleted memory #{record.id}" in out
    assert store.list_memories() == []


def test_memory_add_compound_input_creates_multiple_structured_records(capsys):
    # The exact reported adversarial input, exercised through the real
    # CLI entry point (_handle_memory_command), not just the classifier
    # directly.
    store = FakeMemoryStore()

    _handle_memory_command(store, "add your name is X, my name is Y, my friend name is Z.")

    out = capsys.readouterr().out
    assert out.count("Saved memory #") == 3
    memories = store.list_memories()
    assert len(memories) == 3
    types = {m.memory_type for m in memories}
    assert types == {"ASSISTANT_IDENTITY", "USER_IDENTITY", "RELATIONSHIP"}


def test_memory_delete_unknown_id(capsys):
    store = FakeMemoryStore()

    _handle_memory_command(store, "delete 999")

    assert "No memory with id 999" in capsys.readouterr().out


def test_memory_command_usage_for_unrecognized_subcommand(capsys):
    store = FakeMemoryStore()

    _handle_memory_command(store, "frobnicate")

    assert "usage:" in capsys.readouterr().out


# -- deterministic status/time/privacy natural-language intercept (issues 2-4) -


def test_natural_language_model_query_handled_and_persisted(capsys):
    store = FakeMemoryStore()
    session = store.create_session()
    settings = make_settings()

    handled = _handle_natural_language_status_query(store, session.id, "which model are you using?", settings)

    assert handled is True
    assert settings.ollama_model in capsys.readouterr().out
    stored = store.get_recent_messages(session.id, 10)
    assert [(m.role, m.content) for m in stored] == [
        ("user", "which model are you using?"),
        ("assistant", stored[1].content),
    ]
    assert settings.ollama_model in stored[1].content


def test_natural_language_privacy_query_handled_and_persisted(capsys):
    store = FakeMemoryStore()
    session = store.create_session()
    settings = make_settings()

    handled = _handle_natural_language_status_query(store, session.id, "are saving my data or not ?", settings)

    assert handled is True
    assert len(store.get_recent_messages(session.id, 10)) == 2


def test_natural_language_ordinary_question_not_handled():
    store = FakeMemoryStore()
    session = store.create_session()
    settings = make_settings()

    handled = _handle_natural_language_status_query(store, session.id, "What is 823 * 47?", settings)

    assert handled is False
    assert store.get_recent_messages(session.id, 10) == []  # nothing persisted, falls through to Agent
