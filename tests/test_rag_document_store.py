import pytest

from app.rag.base import Chunk, DocumentMetadata
from app.rag.document_store import RAGDocumentStore


@pytest.fixture
def store(tmp_path):
    s = RAGDocumentStore(tmp_path / "rag.db")
    yield s
    s.close()


def make_metadata(document_id="doc1", path="notes.md", content_hash="hash1") -> DocumentMetadata:
    return DocumentMetadata(
        document_id=document_id, filename=path, path=path, file_type="md",
        ingestion_timestamp="2026-01-01T00:00:00", content_hash=content_hash, page_count=None,
    )


def test_add_and_find_document_by_path(store):
    store.add_document(make_metadata())

    found = store.find_active_document_by_path("notes.md")

    assert found is not None
    assert found.document_id == "doc1"
    assert found.active is True


def test_find_document_by_path_returns_none_when_missing(store):
    assert store.find_active_document_by_path("nope.md") is None


def test_add_chunks_and_get_chunk_with_document(store):
    store.add_document(make_metadata())
    chunk = Chunk(chunk_id="doc1:0", document_id="doc1", text="hello world", chunk_index=0)
    store.add_chunks([chunk])

    fetched_chunk, fetched_doc = store.get_chunk_with_document("doc1:0")

    assert fetched_chunk.text == "hello world"
    assert fetched_doc.filename == "notes.md"


def test_get_chunk_with_document_returns_none_for_unknown_chunk(store):
    chunk, doc = store.get_chunk_with_document("does-not-exist:0")
    assert chunk is None
    assert doc is None


def test_deactivate_document_excludes_it_from_active_lookup(store):
    store.add_document(make_metadata())

    store.deactivate_document("doc1")

    assert store.find_active_document_by_path("notes.md") is None


def test_deactivated_document_chunks_still_joinable_but_marked_inactive(store):
    store.add_document(make_metadata())
    store.add_chunks([Chunk(chunk_id="doc1:0", document_id="doc1", text="old content", chunk_index=0)])
    store.deactivate_document("doc1")

    chunk, doc = store.get_chunk_with_document("doc1:0")

    assert chunk is not None
    assert doc.active is False


def test_list_active_documents_excludes_inactive(store):
    store.add_document(make_metadata(document_id="doc1", path="a.md", content_hash="h1"))
    store.add_document(make_metadata(document_id="doc2", path="b.md", content_hash="h2"))
    store.deactivate_document("doc1")

    active = store.list_active_documents()

    assert [d.document_id for d in active] == ["doc2"]


def test_count_chunks_for_document(store):
    store.add_document(make_metadata())
    store.add_chunks(
        [
            Chunk(chunk_id="doc1:0", document_id="doc1", text="a", chunk_index=0),
            Chunk(chunk_id="doc1:1", document_id="doc1", text="b", chunk_index=1),
        ]
    )

    assert store.count_chunks_for_document("doc1") == 2


def test_page_number_preserved(store):
    store.add_document(DocumentMetadata(
        document_id="doc1", filename="paper.pdf", path="paper.pdf", file_type="pdf",
        ingestion_timestamp="2026-01-01T00:00:00", content_hash="h", page_count=2,
    ))
    store.add_chunks([Chunk(chunk_id="doc1:0", document_id="doc1", text="text", chunk_index=0, page_number=2)])

    chunk, _ = store.get_chunk_with_document("doc1:0")

    assert chunk.page_number == 2
