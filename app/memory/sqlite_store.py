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

V1.2: adds two nullable columns to `memories` (`memory_type`,
`structured_data` -- a JSON blob) for the structured identity/
relationship metadata described in app/memory/base.py. This is a
backward-compatible migration, not a new table: a database created
before V1.2 gets these columns added via `ALTER TABLE` the first time
it's opened with this version (see `_migrate_add_columns`); existing
rows read back with both columns NULL, which every V1.2 code path
treats as "unclassified," not an error -- V1.0/V1.1 databases remain
fully readable, and their memories keep working exactly as before
(plain keyword-overlap retrieval), just without the new structured
lookups below.
"""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
    updated_at TEXT NOT NULL,
    memory_type TEXT,
    structured_data TEXT
);
CREATE INDEX IF NOT EXISTS idx_memories_category ON memories(category);
"""
# idx_memories_memory_type is created in _migrate_add_columns, not here:
# this script runs unconditionally on every open, including against a
# pre-V1.2 database where the memories table already exists (so
# CREATE TABLE IF NOT EXISTS is a no-op) but the memory_type column
# doesn't yet -- an index on it here would fail before the migration
# below has a chance to add the column.

# Columns added after the original V1.0/V1.1 schema shipped. Applied via
# ALTER TABLE, guarded by a PRAGMA table_info check so it's safe to run
# against a database that already has them (fresh V1.2+ databases get
# them for free from _SCHEMA's CREATE TABLE above; this only matters for
# a database that existed before this migration was added).
_MIGRATED_COLUMNS = (
    ("memory_type", "TEXT"),
    ("structured_data", "TEXT"),
)

_WORD_RE = re.compile(r"[a-z0-9]+")

# V1.1: excluded from keyword-overlap scoring in retrieve_memories -- a
# small, fixed set of common function words that carry no topical
# meaning on their own. Documented false positive (docs/architecture.md
# Known limitations): "my"/"is" alone caused an unrelated memory to
# match a query that shared no actual topic word with it. This does not
# touch _is_broad_personal_memory_query's pattern matching or its
# recency fallback -- only the ordinary keyword-overlap path below.
_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "i", "me", "my", "mine", "you", "your", "yours", "he", "him", "his",
    "she", "her", "hers", "it", "its", "we", "us", "our", "ours",
    "they", "them", "their", "theirs", "this", "that", "these", "those",
    "of", "to", "in", "on", "at", "for", "with", "and", "or", "but",
    "do", "does", "did", "what", "which", "who", "whom", "have", "has", "had",
})


def _meaningful_words(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower())) - _STOPWORDS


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
        self._migrate_add_columns()
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def _migrate_add_columns(self) -> None:
        existing = {row[1] for row in self._conn.execute("PRAGMA table_info(memories)").fetchall()}
        for column, sql_type in _MIGRATED_COLUMNS:
            if column not in existing:
                self._conn.execute(f"ALTER TABLE memories ADD COLUMN {column} {sql_type}")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_memory_type ON memories(memory_type)")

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

    def store_memory(
        self,
        content: str,
        category: str,
        source: str,
        memory_type: str | None = None,
        structured_data: dict[str, Any] | None = None,
    ) -> MemoryRecord:
        now = _now()
        structured_json = json.dumps(structured_data) if structured_data is not None else None
        try:
            cursor = self._conn.execute(
                "INSERT INTO memories (content, category, source, created_at, updated_at, memory_type, structured_data) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (content, category, source, now, now, memory_type, structured_json),
            )
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        return MemoryRecord(
            id=cursor.lastrowid, content=content, category=category, source=source,
            created_at=now, updated_at=now, memory_type=memory_type, structured_data=structured_data,
        )

    def retrieve_memories(self, query: str, limit: int) -> list[MemoryRecord]:
        if _is_broad_personal_memory_query(query):
            return self._fetch_all_memories_desc()[:limit]

        query_words = _meaningful_words(query)
        if not query_words:
            return []

        all_memories = self._fetch_all_memories_desc()
        scored = [(len(query_words & _meaningful_words(m.content)), m) for m in all_memories]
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

    # -- structured lookups (V1.2) ------------------------------------------

    def get_latest_user_identity(self, attribute: str = "name") -> MemoryRecord | None:
        # _fetch_all_memories_desc is already newest-first (id DESC), so
        # the first structural match IS "newest explicit fact wins" --
        # no separate conflict-resolution step needed.
        for record in self._fetch_all_memories_desc():
            if record.memory_type == "USER_IDENTITY" and record.structured_data:
                if record.structured_data.get("attribute") == attribute:
                    return record
        return None

    def get_latest_assistant_identity(self, attribute: str = "name") -> MemoryRecord | None:
        for record in self._fetch_all_memories_desc():
            if record.memory_type == "ASSISTANT_IDENTITY" and record.structured_data:
                if record.structured_data.get("attribute") == attribute:
                    return record
        return None

    def find_relationships(
        self, *, entity_name: str | None = None, relationship: str | None = None
    ) -> list[MemoryRecord]:
        results = []
        for record in self._fetch_all_memories_desc():
            if record.memory_type != "RELATIONSHIP" or not record.structured_data:
                continue
            if entity_name is not None and record.structured_data.get("subject", "").lower() != entity_name.lower():
                continue
            if relationship is not None and record.structured_data.get("relationship", "").lower() != relationship.lower():
                continue
            results.append(record)
        return results

    def _fetch_all_memories_desc(self) -> list[MemoryRecord]:
        rows = self._conn.execute(
            "SELECT id, content, category, source, created_at, updated_at, memory_type, structured_data "
            "FROM memories ORDER BY id DESC"
        ).fetchall()
        return [self._row_to_record(r) for r in rows]

    @staticmethod
    def _row_to_record(row) -> MemoryRecord:
        structured_data = json.loads(row[7]) if row[7] else None
        return MemoryRecord(
            id=row[0], content=row[1], category=row[2], source=row[3],
            created_at=row[4], updated_at=row[5],
            memory_type=row[6], structured_data=structured_data,
        )
