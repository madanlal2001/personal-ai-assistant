"""
Centralized configuration loading.

Reads plain values from environment variables (optionally supplied via
a local .env file). This module knows nothing about Ollama, FAISS, or
any other concrete backend -- it just supplies configuration that gets
passed into constructors elsewhere.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Settings:
    ollama_host: str
    ollama_model: str
    ollama_timeout_seconds: float
    sqlite_db_path: str
    max_conversation_messages: int
    max_memory_results: int
    max_tools_in_context: int
    max_tool_description_chars: int
    max_tool_result_chars: int
    documents_dir: str
    embedding_model: str
    rag_index_path: str
    rag_chunk_size: int
    rag_chunk_overlap: int
    rag_top_k: int
    rag_score_threshold: float
    rag_max_document_size_bytes: int
    notes_dir: str = ""  # empty = personal notes feature off
    # Where the Ollama server really runs, shown by /status and /privacy. Set it
    # when OLLAMA_HOST is a tunnel (127.0.0.1) to another machine.
    ollama_location: str = ""
    # SSH name of the GPU machine, for "is the GPU busy?" (empty = off).
    gpu_host: str = ""
    # Screen helper (optional; off while vision_model is empty). A vision
    # model such as qwen2.5vl:7b answers questions about a screenshot.
    vision_model: str = ""
    vision_keep_alive: str = "2m"  # unload soon: the text model needs the GPU
    vision_num_ctx: int = 8192  # a 1280x720 screenshot is about 1,200 tokens
    screen_max_side: int = 1280  # screenshots are scaled down to this
    screen_max_image_bytes: int = 4 * 1024 * 1024
    # Save screen questions and answers in the chat history (text only,
    # never the image). Off: they are shown once and forgotten.
    screen_save_history: bool = True
    # Let the diary turn screen chats into memories and tasks. Off by
    # default: what was on screen stays out of long-term memory.
    screen_to_memory: bool = False
    # "quick": the whole screen (GNOME may ask to allow it); "pick": choose
    # a window or area each time in GNOME's screenshot tool.
    screen_capture: str = "quick"


def load_settings() -> Settings:
    return Settings(
        ollama_host=os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434"),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5:3b-instruct"),
        ollama_timeout_seconds=float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120")),
        sqlite_db_path=os.getenv("SQLITE_DB_PATH", "data/assistant.db"),
        max_conversation_messages=int(os.getenv("MAX_CONVERSATION_MESSAGES", "12")),
        max_memory_results=int(os.getenv("MAX_MEMORY_RESULTS", "5")),
        max_tools_in_context=int(os.getenv("MAX_TOOLS_IN_CONTEXT", "5")),
        max_tool_description_chars=int(os.getenv("MAX_TOOL_DESCRIPTION_CHARS", "600")),
        max_tool_result_chars=int(os.getenv("MAX_TOOL_RESULT_CHARS", "6000")),
        documents_dir=os.getenv("DOCUMENTS_DIR", "data/documents"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        rag_index_path=os.getenv("RAG_INDEX_PATH", "data/vector_store/faiss.index"),
        rag_chunk_size=int(os.getenv("RAG_CHUNK_SIZE", "800")),
        rag_chunk_overlap=int(os.getenv("RAG_CHUNK_OVERLAP", "100")),
        rag_top_k=int(os.getenv("RAG_TOP_K", "4")),
        rag_score_threshold=float(os.getenv("RAG_SCORE_THRESHOLD", "0.3")),
        rag_max_document_size_bytes=int(os.getenv("RAG_MAX_DOCUMENT_SIZE_BYTES", str(10 * 1024 * 1024))),
        notes_dir=os.getenv("NOTES_DIR", "").strip(),
        ollama_location=os.getenv("OLLAMA_LOCATION", "").strip(),
        gpu_host=os.getenv("GPU_HOST", "").strip(),
        vision_model=os.getenv("VISION_MODEL", "").strip(),
        vision_keep_alive=_keep_alive("VISION_KEEP_ALIVE", "2m"),
        vision_num_ctx=_int_in_range("VISION_NUM_CTX", 8192, 2048, 32768),
        screen_max_side=_int_in_range("SCREEN_MAX_SIDE", 1280, 320, 3840),
        screen_max_image_bytes=_int_in_range("SCREEN_MAX_IMAGE_BYTES", 4 * 1024 * 1024,
                                             64 * 1024, 16 * 1024 * 1024),
        screen_save_history=_flag("SCREEN_SAVE_HISTORY", True),
        screen_to_memory=_flag("SCREEN_TO_MEMORY", False),
        screen_capture=_choice("SCREEN_CAPTURE", "quick", ("quick", "pick")),
    )


# The screen helper is optional: a wrong value in its settings falls back to
# the default with a warning instead of stopping the whole assistant.

def _int_in_range(name: str, default: int, low: int, high: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = None
    if value is None or not low <= value <= high:
        logger.warning("%s=%r is not a whole number from %d to %d; using %d", name, raw, low, high, default)
        return default
    return value


def _flag(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    logger.warning("%s=%r should be on or off; using %s", name, raw, "on" if default else "off")
    return default


def _choice(name: str, default: str, allowed: tuple[str, ...]) -> str:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw not in allowed:
        logger.warning("%s=%r should be one of %s; using %s", name, raw, ", ".join(allowed), default)
        return default
    return raw


_DURATION = re.compile(r"\d+(?:\.\d+)?(?:ms|s|m|h)|0|-1")  # Ollama needs a unit, except 0 / -1


def _keep_alive(name: str, default: str) -> str:
    """An Ollama duration: "2m", "30s", "1h", "0" (unload right away)."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    if not _DURATION.fullmatch(raw):
        logger.warning("%s=%r is not a duration like 2m or 30s; using %s", name, raw, default)
        return default
    return raw
