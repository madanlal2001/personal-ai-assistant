"""
SQLiteMemoryStore: the (only, for now) MemoryStore implementation.

Schema (created on first use if missing):
  sessions  (id, created_at, updated_at)
  messages  (id, session_id, role, content, timestamp)
  memories  (id, content, category, source, created_at, updated_at)

One connection per instance, opened once and reused -- fine for the
single-threaded CLI this serves today. `PRAGMA foreign_keys = ON` is set
so `messages.session_id` actually enforces referential integrity.

Pre-GitHub hardening pass fix: `retrieve_memories` special-cases broad
personal-memory questions ("what do you know about me?") with a narrow
deterministic pattern match, falling back to bounded recency instead of
keyword-overlap scoring for that query shape only -- see
`_is_broad_personal_memory_query`. Found via manual testing: pure
keyword overlap returns nothing for these questions no matter what's
stored, since the question and the stored fact typically share zero
words.
"""

from __future__ import annotations

import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from app.memory.base import MemoryRecord, MemoryStore, Session, StoredMessage

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    timestamp TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id);

CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content TEXT NOT NULL,
    category TEXT NOT NULL,
    source TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memories_category ON memories(category);
"""

_WORD_RE = re.compile(r"[a-z0-9]+")

# Broad personal-memory questions ("what do you know about me?") share
# essentially no words with what's actually stored (a memory like "My
# research project is refrigerant screening" has zero token overlap with
# the question asking about it), so keyword-overlap scoring always
# returns empty for exactly the query shape where surfacing memory
# matters most -- confirmed via manual testing, not a hypothesis. This
# is a narrow, deterministic pattern match (not semantic understanding,
# not another LLM) that swaps in bounded recency instead of relevance
# scoring for this specific case only; ordinary queries are unaffected.
_BROAD_PERSONAL_MEMORY_PATTERNS = (
    re.compile(r"\bwhat do you know about me\b", re.IGNORECASE),
    re.compile(r"\bwhat do you remember about me\b", re.IGNORECASE),
    re.compile(r"\btell me about me\b", re.IGNORECASE),
    re.compile(r"\bwhat have you (got|stored) (on|about) me\b", re.IGNORECASE),
    re.compile(r"\bwhat have i told you( about myself)?\b", re.IGNORECASE),
    re.compile(r"\bwhat (information|details|facts) do you have (on|about) me\b", re.IGNORECASE),
    re.compile(r"\bdo you know (anything|something) about me\b", re.IGNORECASE),
)


def _is_broad_personal_memory_query(query: str) -> bool:
    return any(p.search(query) for p in _BROAD_PERSONAL_MEMORY_PATTERNS)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteMemoryStore(MemoryStore):
    def __init__(self, db_path: str | Path) -> None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path))
        self._conn.execute("PRAGMA foreign_keys = ON")
        # WAL + synchronous=NORMAL: still crash-safe for application-level
        # failures, just not power-loss-safe on every single write. A
        # reasonable tradeoff for a local single-user assistant -- the
        # default (synchronous=FULL) fsyncs on every commit, which is
        # unnecessary durability for this use case at a real latency cost.
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = NORMAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # -- conversation memory --------------------------------------------

    def create_session(self) -> Session:
        session_id = uuid.uuid4().hex
        now = _now()
        try:
            self._conn.execute(
                "INSERT INTO sessions (id, created_at, updated_at) VALUES (?, ?, ?)",
                (session_id, now, now),
            )
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        return Session(id=session_id, created_at=now, updated_at=now)

    def get_session(self, session_id: str) -> Session | None:
        row = self._conn.execute(
            "SELECT id, created_at, updated_at FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if row is None:
            return None
        return Session(id=row[0], created_at=row[1], updated_at=row[2])

    def add_message(self, session_id: str, role: str, content: str) -> None:
        now = _now()
        try:
            self._conn.execute(
                "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
                (session_id, role, content, now),
            )
            self._conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    def get_recent_messages(self, session_id: str, limit: int) -> list[StoredMessage]:
        rows = self._conn.execute(
            "SELECT session_id, role, content, timestamp FROM messages "
            "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
        rows.reverse()  # chronological order
        return [StoredMessage(session_id=r[0], role=r[1], content=r[2], timestamp=r[3]) for r in rows]

    # -- controlled long-term memory --------------------------------------

    def store_memory(self, content: str, category: str, source: str) -> MemoryRecord:
        now = _now()
        try:
            cursor = self._conn.execute(
                "INSERT INTO memories (content, category, source, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (content, category, source, now, now),
            )
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        return MemoryRecord(
            id=cursor.lastrowid, content=content, category=category, source=source,
            created_at=now, updated_at=now,
        )

    def retrieve_memories(self, query: str, limit: int) -> list[MemoryRecord]:
        if _is_broad_personal_memory_query(query):
            return self._fetch_all_memories_desc()[:limit]

        query_words = set(_WORD_RE.findall(query.lower()))
        if not query_words:
            return []

        all_memories = self._fetch_all_memories_desc()
        scored = [
            (len(query_words & set(_WORD_RE.findall(m.content.lower()))), m) for m in all_memories
        ]
        matched = [(score, m) for score, m in scored if score > 0]
        # Stable sort: ties keep their original (most-recent-first) order,
        # giving recency as the tiebreaker without a second sort key.
        matched.sort(key=lambda pair: pair[0], reverse=True)
        return [m for _, m in matched[:limit]]

    def list_memories(self, category: str | None = None) -> list[MemoryRecord]:
        if category is not None:
            return [m for m in self._fetch_all_memories_desc() if m.category == category]
        return self._fetch_all_memories_desc()

    def delete_memory(self, memory_id: int) -> bool:
        try:
            cursor = self._conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        return cursor.rowcount > 0

    def _fetch_all_memories_desc(self) -> list[MemoryRecord]:
        rows = self._conn.execute(
            "SELECT id, content, category, source, created_at, updated_at "
            "FROM memories ORDER BY id DESC"
        ).fetchall()
        return [
            MemoryRecord(id=r[0], content=r[1], category=r[2], source=r[3], created_at=r[4], updated_at=r[5])
            for r in rows
        ]
