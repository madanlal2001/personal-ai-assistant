import pytest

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


# --- Screen helper settings (step 1) ------------------------------------------

SCREEN_VARS = ["VISION_MODEL", "VISION_KEEP_ALIVE", "VISION_NUM_CTX", "SCREEN_MAX_SIDE",
               "SCREEN_MAX_IMAGE_BYTES", "SCREEN_SAVE_HISTORY", "SCREEN_TO_MEMORY", "SCREEN_CAPTURE"]


def _clear_screen_env(monkeypatch):
    for name in SCREEN_VARS:
        monkeypatch.delenv(name, raising=False)


def test_screen_helper_is_off_and_private_by_default(monkeypatch):
    _clear_screen_env(monkeypatch)
    s = load_settings()
    assert s.vision_model == ""  # off until a vision model is set
    assert s.vision_keep_alive == "2m"
    assert s.vision_num_ctx == 8192
    assert s.screen_max_side == 1280
    assert s.screen_max_image_bytes == 4 * 1024 * 1024
    assert s.screen_save_history is True
    assert s.screen_to_memory is False  # screen content stays out of long-term memory
    assert s.screen_capture == "quick"


def test_screen_settings_read_env(monkeypatch):
    _clear_screen_env(monkeypatch)
    monkeypatch.setenv("VISION_MODEL", " qwen2.5vl:7b ")
    monkeypatch.setenv("VISION_KEEP_ALIVE", "30s")
    monkeypatch.setenv("VISION_NUM_CTX", "4096")
    monkeypatch.setenv("SCREEN_MAX_SIDE", "1600")
    monkeypatch.setenv("SCREEN_SAVE_HISTORY", "off")
    monkeypatch.setenv("SCREEN_TO_MEMORY", "yes")
    s = load_settings()
    assert (s.vision_model, s.vision_keep_alive, s.vision_num_ctx, s.screen_max_side) == \
        ("qwen2.5vl:7b", "30s", 4096, 1600)
    assert s.screen_save_history is False
    assert s.screen_to_memory is True


@pytest.mark.parametrize("name,value", [
    ("VISION_NUM_CTX", "lots"), ("VISION_NUM_CTX", "999999"), ("SCREEN_MAX_SIDE", "10"),
    ("SCREEN_MAX_IMAGE_BYTES", "-5"), ("VISION_KEEP_ALIVE", "2 minutes"), ("VISION_KEEP_ALIVE", "30"),
    ("SCREEN_SAVE_HISTORY", "maybe"), ("SCREEN_TO_MEMORY", "sometimes"), ("SCREEN_CAPTURE", "spy"),
])
def test_bad_screen_values_fall_back_without_breaking_jarvis(monkeypatch, caplog, name, value):
    _clear_screen_env(monkeypatch)
    monkeypatch.setenv(name, value)
    s = load_settings()  # must not raise
    _clear_screen_env(monkeypatch)
    assert s == load_settings()  # every screen value is back at its default
    assert name in caplog.text


@pytest.mark.parametrize("value", ["0", "-1", "500ms", "1.5h", "10m"])
def test_valid_keep_alive_durations(monkeypatch, value):
    monkeypatch.setenv("VISION_KEEP_ALIVE", value)
    assert load_settings().vision_keep_alive == value


def test_pick_capture_mode(monkeypatch):
    monkeypatch.setenv("SCREEN_CAPTURE", "Pick")
    assert load_settings().screen_capture == "pick"
