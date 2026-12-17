import pytest

from app.rag.chunker import chunk_text


def test_empty_document_produces_no_chunks():
    assert chunk_text("", document_id="doc1") == []
    assert chunk_text("   \n  ", document_id="doc1") == []


def test_short_document_produces_one_chunk():
    chunks = chunk_text("A short document.", document_id="doc1", chunk_size=800, overlap=100)

    assert len(chunks) == 1
    assert chunks[0].text == "A short document."
    assert chunks[0].chunk_id == "doc1:0"
    assert chunks[0].document_id == "doc1"
    assert chunks[0].chunk_index == 0


def test_long_document_splits_into_multiple_chunks():
    text = "word " * 500  # 2500 chars, well over chunk_size
    chunks = chunk_text(text, document_id="doc1", chunk_size=800, overlap=100)

    assert len(chunks) > 1
    assert all(len(c.text) <= 800 for c in chunks)
    assert all(c.text.strip() for c in chunks)  # no empty chunks


def test_chunk_indices_and_ids_are_sequential():
    text = "word " * 500
    chunks = chunk_text(text, document_id="doc1", chunk_size=800, overlap=100)

    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert [c.chunk_id for c in chunks] == [f"doc1:{i}" for i in range(len(chunks))]


def test_overlap_means_consecutive_chunks_share_content():
    text = "".join(f"sentence{i} " for i in range(200))  # long deterministic text
    chunks = chunk_text(text, document_id="doc1", chunk_size=200, overlap=50)

    assert len(chunks) > 1
    # The tail of chunk N and the head of chunk N+1 should overlap.
    tail = chunks[0].text[-30:]
    assert tail in chunks[1].text or chunks[1].text.startswith(tail[-10:])


def test_metadata_preserved_across_chunks():
    text = "word " * 500
    chunks = chunk_text(text, document_id="doc-xyz", chunk_size=800, overlap=100, page_number=3)

    assert all(c.document_id == "doc-xyz" for c in chunks)
    assert all(c.page_number == 3 for c in chunks)


def test_start_chunk_index_offsets_numbering():
    text = "word " * 500
    chunks = chunk_text(text, document_id="doc1", chunk_size=800, overlap=100, start_chunk_index=10)

    assert chunks[0].chunk_index == 10
    assert chunks[0].chunk_id == "doc1:10"


def test_invalid_overlap_rejected():
    with pytest.raises(ValueError):
        chunk_text("some text", document_id="doc1", chunk_size=100, overlap=100)
    with pytest.raises(ValueError):
        chunk_text("some text", document_id="doc1", chunk_size=100, overlap=150)


def test_invalid_chunk_size_rejected():
    with pytest.raises(ValueError):
        chunk_text("some text", document_id="doc1", chunk_size=0, overlap=0)


def test_no_empty_chunks_even_with_whitespace_boundaries():
    text = "word1 " + (" " * 50) + "word2"
    chunks = chunk_text(text, document_id="doc1", chunk_size=10, overlap=2)

    assert all(c.text.strip() for c in chunks)


def test_chunks_start_and_end_on_whole_words():
    text = " ".join(f"word{i} critical temperature range." for i in range(120))
    words = set(text.split())
    chunks = chunk_text(text, "doc", chunk_size=200, overlap=30)
    assert len(chunks) > 3
    assert all(set(c.text.split()) <= words for c in chunks)
    assert all(len(c.text) <= 200 for c in chunks)
    assert chunks[-1].text.endswith("word119 critical temperature range.")


def test_text_without_spaces_still_terminates():
    chunks = chunk_text("x" * 1000, "doc", chunk_size=100, overlap=20)
    assert "".join(c.text for c in chunks).count("x") >= 1000
