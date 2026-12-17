"""Regression tests from a real session: files copied into the documents
folder but never indexed, and natural paths being rejected."""
import pytest

from app.main import _handle_ingest_command, _normalize_ingest_path, _print_pending_files
from app.rag.document_store import RAGDocumentStore
from app.rag.ingest import DocumentIngestionService
from app.rag.loaders import default_loaders
from app.rag.vector_store import FAISSVectorStore
from tests.fakes import FakeEmbeddingProvider
from tests.test_cli import make_settings


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "paper.md").write_text("Refrigerant paper text.")
    return folder


@pytest.fixture
def service(docs, tmp_path):
    embedder = FakeEmbeddingProvider()
    return DocumentIngestionService(
        docs, default_loaders(), embedder,
        FAISSVectorStore(tmp_path / "i.index", embedder.dimension), RAGDocumentStore(tmp_path / "d.db"),
    )


def test_pending_files_new_indexed_changed(service, docs, capsys):
    assert service.pending_files() == ["paper.md"]
    _print_pending_files(service)
    assert "paper.md" in capsys.readouterr().out
    service.ingest_path(".")
    assert service.pending_files() == []
    (docs / "paper.md").write_text("Changed.")
    assert service.pending_files() == ["paper.md"]


def test_natural_paths_inside_documents_folder(docs, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for typed in ("paper.md", "docs/paper.md", str(docs / "paper.md"), f"'{docs / 'paper.md'}'"):
        assert _normalize_ingest_path(typed, "docs") == "paper.md"
    assert _normalize_ingest_path("docs", "docs") == "."


def test_outside_path_still_rejected_with_help(service, docs, tmp_path, capsys):
    outside = tmp_path / "private.md"
    outside.write_text("secret")
    settings = make_settings(documents_dir=str(docs))
    for typed in (str(outside), "../private.md"):
        _handle_ingest_command(typed, service, settings)
        out = capsys.readouterr().out
        assert "Documents ingested: 0" in out and "/ingest ." in out
