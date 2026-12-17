"""
Deterministic, character-based chunking. No LLM involved.

Defaults: DEFAULT_CHUNK_SIZE_CHARS=800, DEFAULT_CHUNK_OVERLAP_CHARS=100.
Chosen because all-MiniLM-L6-v2 (the default embedding model, see
app/rag/embeddings.py) truncates input at 256 word-piece tokens --
roughly 1000-1300 characters of English prose. 800 chars stays
comfortably under that with room for overlap, so a chunk is unlikely to
be silently truncated by the model itself. 100 chars of overlap (~12%)
keeps a sentence that straddles a chunk boundary readable in at least
one of the two chunks, without doubling storage/embedding cost the way
50% overlap would.
"""

from __future__ import annotations

import re

from app.rag.base import Chunk

DEFAULT_CHUNK_SIZE_CHARS = 800
DEFAULT_CHUNK_OVERLAP_CHARS = 100


# A chunk may end up to this fraction early to finish a sentence or line.
_MAX_EARLY_END = 0.25


def _break_point(text: str, start: int, end: int) -> int:
    """Best place to end a chunk at or before `end`: after a sentence,
    else a line, else a word. Falls back to `end` (one very long word)."""
    earliest = max(start + 1, end - int((end - start) * _MAX_EARLY_END))
    window = text[earliest:end]
    for pattern in (r"[.!?]\s", r"\n", r"\s"):
        matches = list(re.finditer(pattern, window))
        if matches:
            return earliest + matches[-1].end()
    return end


def _word_start(text: str, position: int, limit: int) -> int:
    """Move forward to the start of the next word, but never past `limit`."""
    while position < limit and not text[position - 1].isspace():
        position += 1
    return position


def chunk_text(
    text: str,
    document_id: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE_CHARS,
    overlap: int = DEFAULT_CHUNK_OVERLAP_CHARS,
    page_number: int | None = None,
    start_chunk_index: int = 0,
) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and less than chunk_size")

    text = text.strip()
    if not text:
        return []

    # Short documents: one chunk, no need to split at all.
    if len(text) <= chunk_size:
        return [
            Chunk(
                chunk_id=f"{document_id}:{start_chunk_index}",
                document_id=document_id,
                text=text,
                chunk_index=start_chunk_index,
                page_number=page_number,
            )
        ]

    chunks: list[Chunk] = []
    idx = start_chunk_index
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            end = _break_point(text, start, end)
        piece = text[start:end].strip()
        if piece:  # never emit an empty chunk (e.g. a boundary landing on whitespace)
            chunks.append(
                Chunk(
                    chunk_id=f"{document_id}:{idx}",
                    document_id=document_id,
                    text=piece,
                    chunk_index=idx,
                    page_number=page_number,
                )
            )
            idx += 1
        if end >= text_len:
            break
        start = _word_start(text, max(end - overlap, start + 1), end)

    return chunks
