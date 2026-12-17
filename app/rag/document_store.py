"""
RAGDocumentStore: SQLite-backed storage for document metadata and chunk
text, keyed the same way as FAISSVectorStore's chunk_ids so a FAISS
search result can be joined back to real text and provenance.

Not part of the Agent's dependency graph -- only LocalRetriever and the
ingestion service (app/rag/ingest.py) use this directly. Kept as a plain
SQLite class rather than behind its own ABC/interface: the instructions
for this phase name VectorStore/EmbeddingProvider/DocumentLoader/
Retriever as the interfaces to abstract, and explicitly allow "The
metadata store may use SQLite ... Do not put metadata only inside an
in-memory Python object" as an implementation detail rather than another
swap point. Introducing a fifth interface here would be the kind of
unnecessary abstraction layer the project has consistently avoided.

Schema:
  rag_documents  (document_id, filename, path, file_type,
                  ingestion_timestamp, content_hash, page_count, active)
  rag_chunks     (chunk_id, document_id, text, chunk_index, page_number)

`active` supports document re-ingestion without FAISS vector deletion:
when a file's content changes, the old document row is marked inactive
(excluded from retrieval joins) and a new document_id/chunks/vectors are
added. The old vectors remain in the FAISS index but are unreachable
through this store -- a documented tradeoff, see docs/architecture.md.

Every write method rolls back on failure before re-raising, the same
pattern established in Phase 4 after a real dangling-transaction bug
(see docs/security.md) -- applied here from the start rather than
rediscovered.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from app.rag.base import Chunk, DocumentMetadata

_SCHEMA = """
CREATE TABLE IF NOT EXISTS rag_documents (
    document_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    path TEXT NOT NULL,
    file_type TEXT NOT NULL,
    ingestion_timestamp TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    page_count INTEGER,
    active INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_rag_documents_path ON rag_documents(path);

CREATE TABLE IF NOT EXISTS rag_chunks (
    chunk_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    text TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    page_number INTEGER
);
CREATE INDEX IF NOT EXISTS idx_rag_chunks_document_id ON rag_chunks(document_id);
"""


class RAGDocumentStore:
    def __init__(self, db_path: str | Path) -> None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path))
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = NORMAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def add_document(self, metadata: DocumentMetadata) -> None:
        try:
            self._conn.execute(
                "INSERT INTO rag_documents "
                "(document_id, filename, path, file_type, ingestion_timestamp, content_hash, page_count, active) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 1)",
                (
                    metadata.document_id, metadata.filename, metadata.path, metadata.file_type,
                    metadata.ingestion_timestamp, metadata.content_hash, metadata.page_count,
                ),
            )
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    def add_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        try:
            self._conn.executemany(
                "INSERT INTO rag_chunks (chunk_id, document_id, text, chunk_index, page_number) "
                "VALUES (?, ?, ?, ?, ?)",
                [(c.chunk_id, c.document_id, c.text, c.chunk_index, c.page_number) for c in chunks],
            )
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    def find_active_document_by_path(self, path: str) -> DocumentMetadata | None:
        row = self._conn.execute(
            "SELECT document_id, filename, path, file_type, ingestion_timestamp, content_hash, page_count, active "
            "FROM rag_documents WHERE path = ? AND active = 1",
            (path,),
        ).fetchone()
        return self._row_to_metadata(row) if row else None

    def deactivate_document(self, document_id: str) -> None:
        try:
            self._conn.execute("UPDATE rag_documents SET active = 0 WHERE document_id = ?", (document_id,))
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    def get_chunk_with_document(self, chunk_id: str) -> tuple[Chunk, DocumentMetadata] | tuple[None, None]:
        row = self._conn.execute(
            "SELECT c.chunk_id, c.document_id, c.text, c.chunk_index, c.page_number, "
            "       d.filename, d.path, d.file_type, d.ingestion_timestamp, d.content_hash, d.page_count, d.active "
            "FROM rag_chunks c JOIN rag_documents d ON c.document_id = d.document_id "
            "WHERE c.chunk_id = ?",
            (chunk_id,),
        ).fetchone()
        if row is None:
            return None, None
        chunk = Chunk(chunk_id=row[0], document_id=row[1], text=row[2], chunk_index=row[3], page_number=row[4])
        metadata = DocumentMetadata(
            document_id=row[1], filename=row[5], path=row[6], file_type=row[7],
            ingestion_timestamp=row[8], content_hash=row[9], page_count=row[10], active=bool(row[11]),
        )
        return chunk, metadata

    def get_chunks_for_document(self, document_id: str) -> list[Chunk]:
        rows = self._conn.execute(
            "SELECT chunk_id, document_id, text, chunk_index, page_number "
            "FROM rag_chunks WHERE document_id = ? ORDER BY chunk_index", (document_id,),
        ).fetchall()
        return [Chunk(chunk_id=r[0], document_id=r[1], text=r[2], chunk_index=r[3], page_number=r[4]) for r in rows]

    def list_active_documents(self) -> list[DocumentMetadata]:
        rows = self._conn.execute(
            "SELECT document_id, filename, path, file_type, ingestion_timestamp, content_hash, page_count, active "
            "FROM rag_documents WHERE active = 1 ORDER BY ingestion_timestamp DESC"
        ).fetchall()
        return [self._row_to_metadata(r) for r in rows]

    def count_chunks_for_document(self, document_id: str) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) FROM rag_chunks WHERE document_id = ?", (document_id,)
        ).fetchone()
        return row[0] if row else 0

    @staticmethod
    def _row_to_metadata(row) -> DocumentMetadata:
        return DocumentMetadata(
            document_id=row[0], filename=row[1], path=row[2], file_type=row[3],
            ingestion_timestamp=row[4], content_hash=row[5], page_count=row[6], active=bool(row[7]),
        )
