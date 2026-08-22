from app.config import load_settings


def test_load_settings_defaults(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("SQLITE_DB_PATH", raising=False)

    settings = load_settings()

    assert settings.ollama_host == "http://127.0.0.1:11434"
    assert settings.ollama_model == "qwen2.5:3b-instruct"
    assert settings.ollama_timeout_seconds == 120.0
    assert settings.sqlite_db_path == "data/assistant.db"


def test_load_settings_reads_env(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://example.local:1234")
    monkeypatch.setenv("OLLAMA_MODEL", "some-model")
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "5")
    monkeypatch.setenv("SQLITE_DB_PATH", "somewhere.db")

    settings = load_settings()

    assert settings.ollama_host == "http://example.local:1234"
    assert settings.ollama_model == "some-model"
    assert settings.ollama_timeout_seconds == 5.0
    assert settings.sqlite_db_path == "somewhere.db"
