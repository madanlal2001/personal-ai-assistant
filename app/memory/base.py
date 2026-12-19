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

V1.2 adds optional structured semantic metadata (`memory_type`,
`structured_data`) alongside the existing free-text `content`/`category`
-- see `app/memory/classifier.py` for how a fact gets classified and
`app/memory/identity.py` for how it's used to answer identity/
relationship questions deterministically instead of leaving the LLM to
infer "is this name the user, or someone else?" from prose alone (the
root cause of V1.2's identity-confusion fixes). Both new fields default
to None/unset -- a memory written before V1.2, or written directly via
`store_memory` without them (as the evaluation harness's benchmark
setup still does, deliberately unclassified), behaves exactly as it did
in V1.1: it's just unstructured content, included in `retrieve_memories`
keyword matching as before, simply invisible to the new structured
lookups below.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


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
    # V1.2, both optional/backward-compatible -- see module docstring.
    # memory_type is one of USER_IDENTITY / USER_ATTRIBUTE / PERSON_ENTITY
    # / RELATIONSHIP / GENERAL_PERSONAL_FACT / UNKNOWN, or None if this
    # memory predates V1.2 or was never classified.
    memory_type: str | None = None
    structured_data: dict[str, Any] | None = None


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
    def store_memory(
        self,
        content: str,
        category: str,
        source: str,
        memory_type: str | None = None,
        structured_data: dict[str, Any] | None = None,
    ) -> MemoryRecord:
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

    # -- structured lookups (V1.2) -----------------------------------------

    @abstractmethod
    def get_latest_user_identity(self, attribute: str = "name") -> MemoryRecord | None:
        """Most recent USER_IDENTITY memory for `attribute` (default
        "name"), or None if none is stored. "Most recent" is the whole
        conflict policy for contradictory identity facts: if the user
        later corrects their stored name, the newest explicit statement
        wins -- see docs/architecture.md's V1.2 section. Never inferred,
        never guessed -- only memories the classifier marked
        USER_IDENTITY are considered."""
        raise NotImplementedError

    @abstractmethod
    def get_latest_assistant_identity(self, attribute: str = "name") -> MemoryRecord | None:
        """Same contract as get_latest_user_identity, but for the
        ASSISTANT's identity (e.g. "your name is X") -- a deliberately
        separate memory_type and lookup, never merged with
        USER_IDENTITY, so "your name is X" can never be read back as
        the user's own name (V1.2.1)."""
        raise NotImplementedError

    @abstractmethod
    def find_relationships(
        self, *, entity_name: str | None = None, relationship: str | None = None
    ) -> list[MemoryRecord]:
        """Explicit RELATIONSHIP memories matching `entity_name` and/or
        `relationship` (case-insensitive equality; either or both may be
        given), newest first. Empty if no such relationship was ever
        explicitly stated -- a person merely being mentioned elsewhere
        (e.g. "Priya called me yesterday") never appears here, since
        nothing infers a relationship from that -- see
        app/memory/classifier.py."""
        raise NotImplementedError
