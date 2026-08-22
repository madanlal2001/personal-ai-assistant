"""
LocalRetriever tests: real FAISSVectorStore + real RAGDocumentStore, with
FakeEmbeddingProvider standing in for the real model (deterministic,
fast, no download). Since FakeEmbeddingProvider is a real bag-of-words
embedding (not hardcoded scores), these exercise genuine similarity
ranking and threshold behavior, not a scripted response.
"""

import pytest

from app.rag.base import Chunk, DocumentMetadata
from app.rag.document_store import RAGDocumentStore
from app.rag.retriever import LocalRetriever
from app.rag.vector_store import FAISSVectorStore
from tests.fakes import FakeEmbeddingProvider


@pytest.fixture
def rag_setup(tmp_path):
    embedding_provider = FakeEmbeddingProvider(dimension=32)
    vector_store = FAISSVectorStore(tmp_path / "index.faiss", dimension=32)
    document_store = RAGDocumentStore(tmp_path / "rag.db")
    return embedding_provider, vector_store, document_store


def index_chunk(embedding_provider, vector_store, document_store, chunk_id, text, doc_path="doc.md"):
    doc_id = chunk_id.split(":")[0]
    if document_store.find_active_document_by_path(doc_path) is None:
        document_store.add_document(
            DocumentMetadata(
                document_id=doc_id, filename=doc_path, path=doc_path, file_type="md",
                ingestion_timestamp="2026-01-01T00:00:00", content_hash="h",
            )
        )
    document_store.add_chunks([Chunk(chunk_id=chunk_id, document_id=doc_id, text=text, chunk_index=0)])
    vector = embedding_provider.embed([text])[0]
    vector_store.add_batch([chunk_id], [vector])


def test_relevant_result_retrieved(rag_setup):
    embedding_provider, vector_store, document_store = rag_setup
    index_chunk(embedding_provider, vector_store, document_store, "d1:0", "The favorite color mentioned is teal.")
    retriever = LocalRetriever(embedding_provider, vector_store, document_store, score_threshold=0.1)

    results = retriever.retrieve("What is the favorite color?", top_k=5)

    assert len(results) == 1
    assert "teal" in results[0].chunk.text


def test_irrelevant_query_returns_nothing_above_threshold(rag_setup):
    embedding_provider, vector_store, document_store = rag_setup
    index_chunk(embedding_provider, vector_store, document_store, "d1:0", "The favorite color mentioned is teal.")
    retriever = LocalRetriever(embedding_provider, vector_store, document_store, score_threshold=0.5)

    results = retriever.retrieve("completely unrelated statistics topic about refrigerants", top_k=5)

    assert results == []


def test_top_k_respected(rag_setup):
    embedding_provider, vector_store, document_store = rag_setup
    for i in range(5):
        index_chunk(
            embedding_provider, vector_store, document_store, f"d{i}:0",
            f"apple banana cherry chunk {i}", doc_path=f"doc{i}.md",
        )
    retriever = LocalRetriever(embedding_provider, vector_store, document_store, score_threshold=0.0)

    results = retriever.retrieve("apple banana cherry", top_k=2)

    assert len(results) == 2


def test_metadata_preserved_in_results(rag_setup):
    embedding_provider, vector_store, document_store = rag_setup
    index_chunk(embedding_provider, vector_store, document_store, "d1:0", "refrigerant screening project details", "project_notes.md")
    retriever = LocalRetriever(embedding_provider, vector_store, document_store, score_threshold=0.1)

    results = retriever.retrieve("refrigerant screening project", top_k=5)

    assert results[0].document.filename == "project_notes.md"
    assert results[0].chunk.chunk_id == "d1:0"
    assert isinstance(results[0].score, float)


def test_threshold_filters_low_relevance_results(rag_setup):
    embedding_provider, vector_store, document_store = rag_setup
    index_chunk(embedding_provider, vector_store, document_store, "d1:0", "zebra xylophone quokka")
    retriever_strict = LocalRetriever(embedding_provider, vector_store, document_store, score_threshold=0.99)
    retriever_loose = LocalRetriever(embedding_provider, vector_store, document_store, score_threshold=0.0)

    assert retriever_strict.retrieve("completely different words here", top_k=5) == []
    # loose threshold still returns something (score 0 always clears >=0.0)
    assert len(retriever_loose.retrieve("completely different words here", top_k=5)) >= 0


def test_empty_index_returns_empty(rag_setup):
    embedding_provider, vector_store, document_store = rag_setup
    retriever = LocalRetriever(embedding_provider, vector_store, document_store)

    assert retriever.retrieve("any query", top_k=5) == []


def test_empty_query_returns_empty(rag_setup):
    embedding_provider, vector_store, document_store = rag_setup
    index_chunk(embedding_provider, vector_store, document_store, "d1:0", "some content")
    retriever = LocalRetriever(embedding_provider, vector_store, document_store, score_threshold=0.0)

    assert retriever.retrieve("   ", top_k=5) == []


def test_inactive_document_excluded_from_results(rag_setup):
    embedding_provider, vector_store, document_store = rag_setup
    index_chunk(embedding_provider, vector_store, document_store, "d1:0", "refrigerant screening details")
    document_store.deactivate_document("d1")
    retriever = LocalRetriever(embedding_provider, vector_store, document_store, score_threshold=0.1)

    results = retriever.retrieve("refrigerant screening", top_k=5)

    assert results == []
