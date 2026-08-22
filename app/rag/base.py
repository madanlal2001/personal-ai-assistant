"""
RAG interfaces and shared data types.

Documents -> DocumentLoader -> chunker -> EmbeddingProvider -> VectorStore
-> Retriever -> ContextManager -> Agent -> Ollama

The Agent depends only on Retriever (optional, like MemoryStore and
ExecutionLogger) -- never on FAISS or sentence-transformers directly.
EmbeddingProvider and VectorStore are internal to the RAG subsystem
(used by LocalRetriever and the ingestion service), not part of Agent's
dependency graph at all.

Provenance is carried through every stage: a Chunk always knows its
document_id and (for paginated sources) page_number; a RetrievedChunk
always carries its DocumentMetadata alongside the text and score, so
source attribution never has to be reconstructed after the fact.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass
class DocumentMetadata:
    document_id: str
    filename: str
    path: str  # relative to the allowed documents directory -- never absolute
    file_type: str
    ingestion_timestamp: str
    content_hash: str
    page_count: int | None = None
    active: bool = True


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    text: str
    chunk_index: int
    page_number: int | None = None


@dataclass
class RetrievedChunk:
    chunk: Chunk
    document: DocumentMetadata
    score: float  # cosine similarity in [-1, 1] in practice usually [0, 1] --
    # a relevance signal, not a correctness guarantee. See docs/security.md.


@dataclass
class LoadedSection:
    """One extracted unit of text from a document, with its page number if
    the format is paginated (PDF) or None otherwise (txt/md/csv/json are
    treated as a single unpaginated section)."""

    text: str
    page_number: int | None = None


class DocumentLoader(ABC):
    @abstractmethod
    def supports(self, path: Path) -> bool:
        raise NotImplementedError

    @abstractmethod
    def load(self, path: Path) -> list[LoadedSection]:
        raise NotImplementedError


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text, same order. Empty
        input returns an empty list -- never calls the underlying model
        with zero texts."""
        raise NotImplementedError

    @property
    @abstractmethod
    def dimension(self) -> int:
        raise NotImplementedError


class VectorStore(ABC):
    """Pure vector storage/search, keyed by chunk_id. Deliberately knows
    nothing about chunk text or document metadata -- that's
    app.rag.document_store.RAGDocumentStore's job. Keeping this interface
    numeric-only is what makes 'replace FAISS with something else' a
    real, contained swap."""

    @abstractmethod
    def add_batch(self, chunk_ids: list[str], vectors: list[list[float]]) -> None:
        raise NotImplementedError

    @abstractmethod
    def search(self, query_vector: list[float], top_k: int) -> list[tuple[str, float]]:
        """Return up to top_k (chunk_id, score) pairs, best first."""
        raise NotImplementedError

    @abstractmethod
    def count(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def save(self) -> None:
        """Persist the index to disk. Reloading happens in the
        implementation's constructor, so a fresh instance pointed at the
        same path picks up everything a previous process saved."""
        raise NotImplementedError


class Retriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Return up to top_k relevant chunks, best first. Applies a
        relevance threshold internally -- chunks that don't clear it are
        never returned, so an empty list means 'nothing relevant found',
        not 'not implemented'. See docs/security.md for what the score
        does and doesn't guarantee."""
        raise NotImplementedError
