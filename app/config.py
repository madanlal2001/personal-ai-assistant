"""
Centralized configuration loading.

Reads plain values from environment variables (optionally supplied via
a local .env file). This module knows nothing about Ollama, FAISS, or
any other concrete backend -- it just supplies configuration that gets
passed into constructors elsewhere.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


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
    )
