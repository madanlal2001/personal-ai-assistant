"""Regression tests from a real session: a journal PDF whose page header
crowded out its content, and broad questions about a named paper."""
import hashlib

import pytest

from app.rag.base import Chunk, DocumentMetadata
from app.rag.document_store import RAGDocumentStore
from app.rag.ingest import DocumentIngestionService
from app.rag.loaders import MarkdownLoader, strip_running_headers
from app.rag.retriever import LocalRetriever, keyword_scores
from app.rag.vector_store import FAISSVectorStore
from tests.fakes import FakeEmbeddingProvider


def test_running_headers_removed_but_body_kept():
    bodies = ["Fluids were screened.\nMany failed.\nSome passed.\n1.5 2.5",
              "Safety data changed.\nRules vary.\nTests went on.\n3.5 4.5",
              "Options stay limited.\nBlends help.\nMore work remains.\n5.5 6.5"]
    pages = [f"{body}\nJournal of Things 178 (2025) 1-9\n{410 + n}" for n, body in enumerate(bodies)]
    assert strip_running_headers(pages) == bodies


def test_short_pdfs_are_untouched():
    pages = ["Same line\nA", "Same line\nB"]
    assert strip_running_headers(pages) == pages


@pytest.fixture
def retriever(tmp_path):
    embedder = FakeEmbeddingProvider()
    vectors = FAISSVectorStore(tmp_path / "i.index", embedder.dimension)
    store = RAGDocumentStore(tmp_path / "d.db")

    def add(doc_id, filename, texts):
        store.add_document(DocumentMetadata(doc_id, filename, filename, "pdf", "", doc_id))
        chunks = [Chunk(f"{doc_id}:{i}", doc_id, t, i, i + 1) for i, t in enumerate(texts)]
        store.add_chunks(chunks)
        vectors.add_batch([c.chunk_id for c in chunks], embedder.embed(texts))

    add("a", "Mclinden_2025.pdf", ["Title and abstract", "Introduction", "Fluid data", "More data",
                                    "6. Discussion\nOptions are limited", "Closing text"])
    add("b", "project_notes.md", ["The project lead is Maya"])
    return LocalRetriever(embedder, vectors, store, score_threshold=0.3)


def test_overview_question_gets_the_opening(retriever):
    result = retriever.retrieve("What is the Mclinden 2025 paper about?", 4)
    assert [r.chunk.chunk_index for r in result[:2]] == [0, 1]
    assert {r.document.filename for r in result} == {"Mclinden_2025.pdf"}
    assert all(r.score >= 0.5 for r in result)


def test_conclusion_question_gets_the_discussion(retriever):
    result = retriever.retrieve("What are the main conclusions of the Mclinden paper?", 4)
    assert [r.chunk.chunk_index for r in result] == [4, 5, 0, 1]


def test_generic_words_do_not_name_a_document(retriever):
    assert retriever._named_document("summarize my project notes") is None
    assert retriever._named_document("What does project_notes.md say?").filename == "project_notes.md"


def test_document_name_removed_from_search_text(retriever):
    document = retriever._named_document("How many fluids does the Mclinden paper list?")
    strip = retriever._without_document_name
    assert strip("How many fluids does the Mclinden 2025 paper list?", document) == "How many fluids does the list?"
    assert strip("Mclinden_2025.pdf?", document) == "Mclinden_2025.pdf?"  # nothing left to search for


def test_exact_words_raise_the_right_passage():
    chunks = [Chunk("a", "d", "Fluids and screening in general", 0), Chunk("b", "d", "Critical temperatures from 46.9", 1),
              Chunk("c", "d", "Screening of fluids", 2)]
    scores = keyword_scores("what critical temperature was used for screening", chunks)
    assert scores["b"] == max(scores.values())
    assert keyword_scores("zzz", chunks) == {"a": 0.0, "b": 0.0, "c": 0.0}


def test_documents_indexed_in_an_older_format_are_pending(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("text")
    embedder = FakeEmbeddingProvider()
    store = RAGDocumentStore(tmp_path / "x.db")
    service = DocumentIngestionService(tmp_path / "docs", [MarkdownLoader()], embedder,
                                       FAISSVectorStore(tmp_path / "x.index", embedder.dimension), store)
    store.add_document(DocumentMetadata("old", "a.md", "a.md", "md", "", hashlib.sha256(b"text").hexdigest()))
    assert service.pending_files() == ["a.md"]
    service.ingest_path(".")
    assert service.pending_files() == []
    assert len(store.list_active_documents()) == 1


def test_unnamed_question_is_reordered_by_keywords_with_true_scores():
    class Vectors:
        def count(self): return 2
        def search(self, vector, top_k): return [("x:0", 0.58), ("y:0", 0.57)]

    class Documents:
        texts = {"x:0": "Refrigerant options are limited", "y:0": "The screening pipeline found a promising candidate"}
        def list_active_documents(self): return []
        def get_chunk_with_document(self, cid):
            return Chunk(cid, cid[0], self.texts[cid], 0), DocumentMetadata(cid[0], f"{cid[0]}.md", "", "md", "", "")

    result = LocalRetriever(FakeEmbeddingProvider(), Vectors(), Documents()).retrieve(
        "what promising candidate did the screening pipeline find", 2)
    assert [(r.chunk.chunk_id, r.score) for r in result] == [("y:0", 0.57), ("x:0", 0.58)]
