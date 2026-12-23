"""
Deterministic, non-LLM answers for questions about the assistant's own
runtime configuration (model/provider/locality), the current date/time,
and its data-persistence/privacy behavior.

Pre-GitHub hardening pass: manual testing found the model answering "I
don't know" or guessing for all three of these -- and it has no way to
know its own runtime configuration or the real system clock, so a
guess is exactly the kind of confident fabrication this project has
consistently refused to allow elsewhere (tool outputs, RAG citations,
memory content). These are answered here, in code, from the actual
`Settings`/system clock -- never delegated to the LLM, never hardcoded.

Natural-language recognition is deliberately narrow regex pattern
matching, not semantic understanding -- the same design precedent as
Agent's "Remember that ..." trigger in app/core/agent.py. Unmatched
phrasing falls through to the normal LLM path unaffected.
"""

from __future__ import annotations

import re
from datetime import datetime

from app.config import Settings

_LOCAL_HOST_PREFIXES = (
    "http://127.0.0.1",
    "http://localhost",
    "http://0.0.0.0",
    "https://127.0.0.1",
    "https://localhost",
)


def is_local_host(host: str) -> bool:
    return host.startswith(_LOCAL_HOST_PREFIXES)


def inference_location(settings: Settings, remote_text: str = "remote") -> str:
    """OLLAMA_LOCATION wins: a tunnel looks local (127.0.0.1) but isn't."""
    if settings.ollama_location:
        return settings.ollama_location
    return "local" if is_local_host(settings.ollama_host) else remote_text


def format_status(settings: Settings) -> str:
    locality = inference_location(settings)
    return "\n".join(
        [
            f"Model: {settings.ollama_model}",
            f"Provider: Ollama ({settings.ollama_host})",
            f"Inference location: {locality}",
            f"Embedding model: {settings.embedding_model} (local, sentence-transformers, CPU)",
            f"Conversation/memory database: {settings.sqlite_db_path}",
            f"RAG index: {settings.rag_index_path}",
        ]
    )


def format_time() -> str:
    now = datetime.now().astimezone()
    tz = now.strftime("%Z") or now.strftime("%z")
    return f"Local system time: {now.strftime('%A, %B %d, %Y, %H:%M:%S')} {tz}".rstrip()


def format_privacy(settings: Settings) -> str:
    locality = inference_location(settings, "a remote server you configured")
    return (
        "This is a local application. What's actually stored, and where:\n"
        f"- Conversation history and explicit long-term memories: local SQLite ({settings.sqlite_db_path}).\n"
        "- Long-term memory is written ONLY when you explicitly use /memory add, say "
        "\"Remember that ...\", or accept a suggestion with /keep -- nothing is saved as a memory automatically.\n"
        "- A diary of each chat (a short summary written by the model when a chat ends) is kept in the "
        "same database and shown to the model as background. See it with /diary, delete entries with "
        "/diary delete <id>.\n"
        "- Your tasks and reminders are kept in the same database. Reminders are shown as desktop "
        "notifications on this computer; nothing is sent anywhere else.\n"
        "- Every agent run and tool call is logged in the same local database, for auditability.\n"
        f"- RAG document embeddings are generated locally using {settings.embedding_model} "
        f"(sentence-transformers) and stored locally in {settings.rag_index_path} and the SQLite database.\n"
        "- The embedding model itself is downloaded from Hugging Face the first time it's needed, "
        "and cached locally after that -- a one-time setup download, not ongoing data transfer.\n"
        f"- LLM inference runs through Ollama at {settings.ollama_host} -- {locality}.\n"
        "- The web_search tool, when used, sends your query to DuckDuckGo's public API over the "
        "network -- that is the one feature that sends anything off this machine during normal use, "
        "and it only runs when a request actually calls for it.\n"
        "Nothing here claims stronger privacy than the code supports: this app does not guarantee "
        "\"nothing ever leaves the machine\" -- web_search is a real exception when it's used."
    )


_MODEL_IDENTITY_PATTERNS = (
    re.compile(r"\bwhich (model|llm)\b", re.IGNORECASE),
    re.compile(r"\bwhat (model|llm)\b", re.IGNORECASE),
    re.compile(r"\bon which model\b", re.IGNORECASE),
    re.compile(r"\bare you (running|working) (on|with)\b", re.IGNORECASE),
    re.compile(r"\bwhat (are you|is this) (running|powered) (on|by)\b", re.IGNORECASE),
)

_TIME_PATTERNS = (
    # Handles "what day is it", "what date is today", and the real
    # observed phrasing "what day and date is today" (both nouns).
    re.compile(r"\bwhat (day|date)( and (day|date))? is (it|today)\b", re.IGNORECASE),
    re.compile(r"\bwhat('?s| is) today'?s date\b", re.IGNORECASE),
    re.compile(r"\btoday'?s date\b", re.IGNORECASE),
    re.compile(r"\bwhat time is it\b", re.IGNORECASE),
    re.compile(r"\bcurrent (time|date)\b", re.IGNORECASE),
)

_PRIVACY_PATTERNS = (
    # "you" made optional: real observed phrasing dropped it ("are
    # saving my data or not?").
    re.compile(r"\b(are|do)( you)? sav(e|ing) my data\b", re.IGNORECASE),
    re.compile(r"\bis my data (being )?saved\b", re.IGNORECASE),
    re.compile(r"\bwhat (data|information) do you (store|save|keep)\b", re.IGNORECASE),
    re.compile(r"\bdo you store my (data|information|conversations?)\b", re.IGNORECASE),
    re.compile(r"\bis this (private|secure)\b", re.IGNORECASE),
    re.compile(r"\bdoes (any|my) data leave (my|this) (machine|computer|device)\b", re.IGNORECASE),
)


def match_deterministic_query(text: str, settings: Settings) -> str | None:
    """Return a deterministic answer if `text` matches a known
    model-identity / time / privacy question pattern, else None."""
    if any(p.search(text) for p in _MODEL_IDENTITY_PATTERNS):
        return format_status(settings)
    if any(p.search(text) for p in _TIME_PATTERNS):
        return format_time()
    if any(p.search(text) for p in _PRIVACY_PATTERNS):
        return format_privacy(settings)
    return None
