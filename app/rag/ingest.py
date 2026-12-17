"""
DocumentIngestionService: orchestrates loader -> chunker -> embedder ->
vector store + document store for one file or a directory tree.

SECURITY: ingestion is restricted to a fixed base directory (same
pattern and reasoning as FileTool, see docs/security.md) -- absolute
paths are rejected, and traversal is blocked by resolving the path and
checking containment. Files over max_document_size_bytes are skipped
rather than loaded into memory.

DEDUPLICATION: a file is identified by its path (relative to the base
directory) plus a SHA-256 hash of its raw bytes. Re-ingesting an
unchanged file is a no-op (skipped, not re-embedded -- embedding is the
expensive step here). Re-ingesting a file whose content changed
supersedes the old document (marked inactive in RAGDocumentStore,
excluded from retrieval) and adds a new one -- see
app/rag/document_store.py's docstring for why old vectors aren't
physically removed from FAISS.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from app.rag.base import Chunk, DocumentLoader, DocumentMetadata, EmbeddingProvider, VectorStore
from app.rag.chunker import DEFAULT_CHUNK_OVERLAP_CHARS, DEFAULT_CHUNK_SIZE_CHARS, chunk_text
from app.rag.document_store import RAGDocumentStore

DEFAULT_MAX_DOCUMENT_SIZE_BYTES = 10 * 1024 * 1024  # matches FileTool's MAX_FILE_SIZE_BYTES


# Change this whenever text extraction or chunking changes. It is part of
# the stored hash, so documents indexed the old way count as changed and
# are re-indexed by the next /ingest.
INDEX_FORMAT = b"2"


def _content_hash(raw_bytes: bytes) -> str:
    return hashlib.sha256(INDEX_FORMAT + b"\0" + raw_bytes).hexdigest()


class IngestPathError(Exception):
    """Raised for a rejected (unsafe) ingestion path."""


@dataclass
class FileIngestResult:
    path: str
    status: str  # "ingested" | "skipped_unchanged" | "skipped_unsupported_type" | "skipped_too_large" | "error"
    chunks_added: int = 0
    error: str | None = None
    embedding_seconds: float | None = None


@dataclass
class IngestReport:
    results: list[FileIngestResult] = field(default_factory=list)
    total_seconds: float = 0.0

    def add(self, result: FileIngestResult) -> None:
        self.results.append(result)

    @property
    def documents_ingested(self) -> int:
        return sum(1 for r in self.results if r.status == "ingested")

    @property
    def chunks_added(self) -> int:
        return sum(r.chunks_added for r in self.results)

    @property
    def errors(self) -> list[FileIngestResult]:
        return [r for r in self.results if r.status == "error"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class DocumentIngestionService:
    def __init__(
        self,
        base_dir: str | Path,
        loaders: list[DocumentLoader],
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        document_store: RAGDocumentStore,
        chunk_size: int = DEFAULT_CHUNK_SIZE_CHARS,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP_CHARS,
        max_document_size_bytes: int = DEFAULT_MAX_DOCUMENT_SIZE_BYTES,
    ) -> None:
        self._base_dir = Path(base_dir).resolve()
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._loaders = loaders
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store
        self._document_store = document_store
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._max_document_size_bytes = max_document_size_bytes

    def ingest_path(self, requested_path: str) -> IngestReport:
        start = time.monotonic()
        report = IngestReport()

        try:
            resolved = self._resolve_safe_path(requested_path)
        except IngestPathError as exc:
            report.add(FileIngestResult(path=requested_path, status="error", error=str(exc)))
            report.total_seconds = round(time.monotonic() - start, 4)
            return report

        if not resolved.exists():
            report.add(FileIngestResult(path=requested_path, status="error", error="path does not exist"))
            report.total_seconds = round(time.monotonic() - start, 4)
            return report

        files = sorted(resolved.rglob("*")) if resolved.is_dir() else [resolved]
        for f in files:
            if not f.is_file():
                continue
            report.add(self._ingest_file(f))

        self._vector_store.save()
        report.total_seconds = round(time.monotonic() - start, 4)
        return report

    def pending_files(self) -> list[str]:
        """Supported files that are new or changed since they were last
        indexed. Compares content hashes only; embeds nothing."""
        pending = []
        for path in sorted(self._base_dir.rglob("*")):
            if not path.is_file() or self._find_loader(path) is None:
                continue
            try:
                if path.stat().st_size > self._max_document_size_bytes:
                    continue
                content_hash = _content_hash(path.read_bytes())
            except OSError:
                continue
            relative_path = str(path.relative_to(self._base_dir))
            existing = self._document_store.find_active_document_by_path(relative_path)
            if existing is None or existing.content_hash != content_hash:
                pending.append(relative_path)
        return pending

    def _resolve_safe_path(self, requested_path: str) -> Path:
        if not requested_path or not requested_path.strip():
            raise IngestPathError("path must not be empty")
        if Path(requested_path).is_absolute():
            raise IngestPathError(f"absolute paths are not allowed: {requested_path!r}")

        candidate = (self._base_dir / requested_path).resolve()
        if candidate != self._base_dir and self._base_dir not in candidate.parents:
            raise IngestPathError(f"path '{requested_path}' escapes the allowed documents directory")
        return candidate

    def _find_loader(self, path: Path) -> DocumentLoader | None:
        for loader in self._loaders:
            if loader.supports(path):
                return loader
        return None

    def _ingest_file(self, path: Path) -> FileIngestResult:
        relative_path = str(path.relative_to(self._base_dir))

        loader = self._find_loader(path)
        if loader is None:
            return FileIngestResult(path=relative_path, status="skipped_unsupported_type")

        size = path.stat().st_size
        if size > self._max_document_size_bytes:
            return FileIngestResult(
                path=relative_path, status="skipped_too_large",
                error=f"{size} bytes exceeds max {self._max_document_size_bytes}",
            )

        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            return FileIngestResult(path=relative_path, status="error", error=str(exc))

        content_hash = _content_hash(raw_bytes)
        existing = self._document_store.find_active_document_by_path(relative_path)
        if existing is not None and existing.content_hash == content_hash:
            return FileIngestResult(path=relative_path, status="skipped_unchanged")

        try:
            sections = loader.load(path)
        except Exception as exc:
            # Malformed/unreadable file content (e.g. a corrupt PDF) --
            # skip this file, don't abort the whole ingestion run.
            return FileIngestResult(path=relative_path, status="error", error=str(exc))

        all_chunks: list[Chunk] = []
        document_id = uuid.uuid4().hex
        chunk_idx = 0
        for section in sections:
            section_chunks = chunk_text(
                section.text, document_id, self._chunk_size, self._chunk_overlap,
                page_number=section.page_number, start_chunk_index=chunk_idx,
            )
            all_chunks.extend(section_chunks)
            chunk_idx += len(section_chunks)

        if not all_chunks:
            return FileIngestResult(path=relative_path, status="error", error="no extractable text")

        embed_start = time.monotonic()
        vectors = self._embedding_provider.embed([c.text for c in all_chunks])
        embed_seconds = time.monotonic() - embed_start

        if existing is not None:
            self._document_store.deactivate_document(existing.document_id)

        metadata = DocumentMetadata(
            document_id=document_id,
            filename=path.name,
            path=relative_path,
            file_type=path.suffix.lstrip(".").lower(),
            ingestion_timestamp=_now(),
            content_hash=content_hash,
            page_count=len({s.page_number for s in sections if s.page_number is not None}) or None,
        )
        self._document_store.add_document(metadata)
        self._document_store.add_chunks(all_chunks)
        self._vector_store.add_batch([c.chunk_id for c in all_chunks], vectors)

        return FileIngestResult(
            path=relative_path, status="ingested",
            chunks_added=len(all_chunks), embedding_seconds=round(embed_seconds, 4),
        )
