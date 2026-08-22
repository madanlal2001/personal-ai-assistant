"""
MemoryStore interface: conversation (session/message) persistence and
controlled long-term memory, behind one interface. The Agent depends
only on this, never on sqlite3 directly -- SQLiteMemoryStore is the only
implementation today.

Long-term memory retrieval (`retrieve_memories`) is deterministic
keyword/recency matching in V1 -- no embeddings, no vector DB (out of
scope for this phase by project constraint). The method signature is
deliberately retrieval-strategy-agnostic: a future semantic/vector
implementation can satisfy the same `MemoryStore` contract without any
change to `Agent` or this interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class Session:
    id: str
    created_at: str
    updated_at: str


@dataclass
class StoredMessage:
    session_id: str
    role: str
    content: str
    timestamp: str


@dataclass
class MemoryRecord:
    id: int
    content: str
    category: str
    source: str
    created_at: str
    updated_at: str


class MemoryStore(ABC):
    # -- conversation memory --------------------------------------------

    @abstractmethod
    def create_session(self) -> Session:
        raise NotImplementedError

    @abstractmethod
    def get_session(self, session_id: str) -> Session | None:
        raise NotImplementedError

    @abstractmethod
    def add_message(self, session_id: str, role: str, content: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_recent_messages(self, session_id: str, limit: int) -> list[StoredMessage]:
        """Return up to `limit` most recent messages, oldest first."""
        raise NotImplementedError

    # -- controlled long-term memory --------------------------------------

    @abstractmethod
    def store_memory(self, content: str, category: str, source: str) -> MemoryRecord:
        raise NotImplementedError

    @abstractmethod
    def retrieve_memories(self, query: str, limit: int) -> list[MemoryRecord]:
        """Deterministic relevance retrieval (keyword overlap + recency
        tiebreak) -- returns only memories with some match to `query`,
        never a generic recency dump. Empty if nothing matches."""
        raise NotImplementedError

    @abstractmethod
    def list_memories(self, category: str | None = None) -> list[MemoryRecord]:
        raise NotImplementedError

    @abstractmethod
    def delete_memory(self, memory_id: int) -> bool:
        """Return True if a memory was deleted, False if the id didn't exist."""
        raise NotImplementedError
