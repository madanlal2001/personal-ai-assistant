import pytest

from app.rag.document_store import RAGDocumentStore
from app.rag.ingest import DocumentIngestionService
from app.rag.loaders import default_loaders
from app.rag.vector_store import FAISSVectorStore
from tests.fakes import FakeEmbeddingProvider


@pytest.fixture
def service(tmp_path):
    base_dir = tmp_path / "documents"
    base_dir.mkdir()
    embedding_provider = FakeEmbeddingProvider(dimension=16)
    vector_store = FAISSVectorStore(tmp_path / "index.faiss", dimension=16)
    document_store = RAGDocumentStore(tmp_path / "rag.db")
    svc = DocumentIngestionService(
        base_dir=base_dir,
        loaders=default_loaders(),
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        document_store=document_store,
        chunk_size=50,
        chunk_overlap=10,
    )
    return svc, base_dir, vector_store, document_store


def test_ingest_single_file(service):
    svc, base_dir, vector_store, document_store = service
    (base_dir / "notes.md").write_text("Some notes about a project.", encoding="utf-8")

    report = svc.ingest_path("notes.md")

    assert report.documents_ingested == 1
    assert report.chunks_added >= 1
    assert vector_store.count() == report.chunks_added
    assert document_store.find_active_document_by_path("notes.md") is not None


def test_ingest_directory(service):
    svc, base_dir, vector_store, document_store = service
    (base_dir / "a.txt").write_text("File A content.", encoding="utf-8")
    (base_dir / "b.md").write_text("File B content.", encoding="utf-8")

    report = svc.ingest_path(".")

    assert report.documents_ingested == 2


def test_reingesting_unchanged_file_is_skipped(service):
    svc, base_dir, vector_store, document_store = service
    (base_dir / "notes.md").write_text("Unchanged content.", encoding="utf-8")
    svc.ingest_path("notes.md")
    chunks_after_first = vector_store.count()

    report = svc.ingest_path("notes.md")

    assert report.results[0].status == "skipped_unchanged"
    assert vector_store.count() == chunks_after_first  # not re-embedded


def test_reingesting_changed_file_supersedes_old_version(service):
    svc, base_dir, vector_store, document_store = service
    (base_dir / "notes.md").write_text("Original content.", encoding="utf-8")
    svc.ingest_path("notes.md")
    original = document_store.find_active_document_by_path("notes.md")

    (base_dir / "notes.md").write_text("Updated content that is different.", encoding="utf-8")
    report = svc.ingest_path("notes.md")

    assert report.results[0].status == "ingested"
    updated = document_store.find_active_document_by_path("notes.md")
    assert updated.document_id != original.document_id


def test_unsupported_file_type_skipped(service):
    svc, base_dir, vector_store, document_store = service
    (base_dir / "program.exe").write_bytes(b"binary content")

    report = svc.ingest_path("program.exe")

    assert report.results[0].status == "skipped_unsupported_type"
    assert report.documents_ingested == 0


def test_too_large_file_skipped(service):
    svc, base_dir, vector_store, document_store = service
    svc._max_document_size_bytes = 10  # force a tiny limit for this test
    (base_dir / "big.txt").write_text("this is definitely more than ten bytes", encoding="utf-8")

    report = svc.ingest_path("big.txt")

    assert report.results[0].status == "skipped_too_large"


def test_absolute_path_rejected(service):
    svc, base_dir, vector_store, document_store = service

    report = svc.ingest_path("/etc/passwd")

    assert report.results[0].status == "error"
    assert "absolute" in report.results[0].error


def test_path_traversal_rejected(service):
    svc, base_dir, vector_store, document_store = service
    (base_dir.parent / "secret.txt").write_text("secret", encoding="utf-8")

    report = svc.ingest_path("../secret.txt")

    assert report.results[0].status == "error"
    assert "escapes" in report.results[0].error


def test_nonexistent_path_reports_error(service):
    svc, base_dir, vector_store, document_store = service

    report = svc.ingest_path("does_not_exist.txt")

    assert report.results[0].status == "error"


def test_metadata_recorded_correctly(service):
    svc, base_dir, vector_store, document_store = service
    (base_dir / "notes.md").write_text("Some content here for metadata check.", encoding="utf-8")

    svc.ingest_path("notes.md")

    doc = document_store.find_active_document_by_path("notes.md")
    assert doc.filename == "notes.md"
    assert doc.file_type == "md"
    assert doc.content_hash
    assert doc.ingestion_timestamp
