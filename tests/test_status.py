"""
Regression tests for the pre-GitHub hardening pass, issues 2/3/4:
model identity, date/time, and privacy questions must be answered
deterministically from actual configuration/the system clock, never
guessed by the LLM.
"""

from datetime import datetime

from app.config import Settings
from app.status import format_privacy, format_status, format_time, is_local_host, match_deterministic_query


def make_settings(**overrides) -> Settings:
    defaults = dict(
        ollama_host="http://127.0.0.1:11434",
        ollama_model="qwen2.5:3b-instruct",
        ollama_timeout_seconds=120.0,
        sqlite_db_path="data/assistant.db",
        max_conversation_messages=12,
        max_memory_results=5,
        max_tools_in_context=5,
        max_tool_description_chars=600,
        max_tool_result_chars=6000,
        documents_dir="data/documents",
        embedding_model="all-MiniLM-L6-v2",
        rag_index_path="data/vector_store/faiss.index",
        rag_chunk_size=800,
        rag_chunk_overlap=100,
        rag_top_k=4,
        rag_score_threshold=0.3,
        rag_max_document_size_bytes=10_000_000,
    )
    defaults.update(overrides)
    return Settings(**defaults)


# -- is_local_host ------------------------------------------------------------


def test_is_local_host_localhost_variants():
    assert is_local_host("http://127.0.0.1:11434") is True
    assert is_local_host("http://localhost:11434") is True
    assert is_local_host("http://0.0.0.0:11434") is True


def test_is_local_host_remote():
    assert is_local_host("http://203.0.113.5:11434") is False
    assert is_local_host("https://my-ollama-server.example.com") is False


# -- format_status (Issue 2) --------------------------------------------------


def test_format_status_reflects_actual_settings_not_hardcoded():
    settings = make_settings(ollama_model="some-other-model:7b", ollama_host="http://127.0.0.1:11434")

    status = format_status(settings)

    assert "some-other-model:7b" in status
    assert "local" in status.lower()
    assert "Ollama" in status


def test_format_status_reports_remote_when_host_is_remote():
    settings = make_settings(ollama_host="http://203.0.113.5:11434")

    status = format_status(settings)

    assert "remote" in status.lower()


def test_format_status_includes_embedding_model_and_storage_paths():
    settings = make_settings(embedding_model="all-MiniLM-L6-v2", sqlite_db_path="custom/path.db")

    status = format_status(settings)

    assert "all-MiniLM-L6-v2" in status
    assert "custom/path.db" in status


# -- format_time (Issue 3) -----------------------------------------------------


def test_format_time_reflects_actual_system_clock():
    before = datetime.now()
    result = format_time()
    after = datetime.now()

    assert str(before.year) in result
    # Sanity: doesn't hardcode a date -- contains today's actual day name.
    assert before.strftime("%A") in result or after.strftime("%A") in result


def test_format_time_does_not_use_web_search():
    # Purely a documentation-level guarantee: format_time has no network
    # calls, no tool dependency -- verified by it being a pure function
    # of datetime.now() with no other imports.
    import inspect

    source = inspect.getsource(format_time)
    assert "requests" not in source
    assert "http" not in source.lower()


# -- format_privacy (Issue 4) --------------------------------------------------


def test_format_privacy_mentions_local_storage():
    settings = make_settings()
    text = format_privacy(settings)

    assert settings.sqlite_db_path in text
    assert "local" in text.lower()


def test_format_privacy_does_not_overclaim_nothing_leaves_machine():
    settings = make_settings()
    text = format_privacy(settings)

    # Must NOT claim absolute privacy -- web_search is a real exception.
    assert "web_search" in text
    assert "does not guarantee" in text.lower() or "one feature that sends" in text.lower()


def test_format_privacy_mentions_explicit_memory_control():
    settings = make_settings()
    text = format_privacy(settings)

    assert "/memory add" in text
    assert "automatically" in text.lower()


def test_format_privacy_no_secrets_or_env_vars_leaked():
    settings = make_settings()
    text = format_privacy(settings)

    assert "OLLAMA_HOST" not in text  # env var names themselves aren't dumped
    assert "os.environ" not in text


# -- natural-language intercept -------------------------------------------------


def test_match_model_identity_question():
    settings = make_settings()
    result = match_deterministic_query("on which model are you working?", settings)

    assert result is not None
    assert settings.ollama_model in result


def test_match_time_question():
    settings = make_settings()
    result = match_deterministic_query("what day and date is today?", settings)

    assert result is not None
    assert "Local system time" in result or str(datetime.now().year) in result


def test_match_privacy_question():
    settings = make_settings()
    result = match_deterministic_query("are you saving my data or not?", settings)

    assert result is not None
    assert settings.sqlite_db_path in result


def test_unmatched_query_returns_none():
    settings = make_settings()
    result = match_deterministic_query("What is 823 * 47?", settings)

    assert result is None


def test_general_knowledge_question_not_intercepted():
    settings = make_settings()
    result = match_deterministic_query("What is the capital of France?", settings)

    assert result is None


# -- exact real-world phrasing from the manual test transcript that -----------
# -- prompted this hardening pass (verbatim, including a real typo) -----------


def test_real_transcript_model_identity_query():
    settings = make_settings()
    result = match_deterministic_query("on which model are you working ?", settings)
    assert result is not None
    assert settings.ollama_model in result


def test_real_transcript_date_query():
    settings = make_settings()
    result = match_deterministic_query("what day and date is today ?", settings)
    assert result is not None


def test_real_transcript_privacy_query_with_typo():
    # Actual transcript text dropped "you": "are saving my data or not ?"
    settings = make_settings()
    result = match_deterministic_query("are saving my data or not ?", settings)
    assert result is not None
    assert settings.sqlite_db_path in result


def test_location_label_overrides_tunnel_address():
    from app.status import format_privacy, format_status
    from tests.test_cli import make_settings
    settings = make_settings(ollama_host="http://127.0.0.1:11500", ollama_location="lab GPU (SSH tunnel)")
    assert "Inference location: lab GPU (SSH tunnel)" in format_status(settings)
    assert "lab GPU (SSH tunnel)" in format_privacy(settings)
    assert "Inference location: local" in format_status(make_settings())
