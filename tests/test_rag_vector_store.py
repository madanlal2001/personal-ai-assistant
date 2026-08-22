"""
Tests the real FAISSVectorStore with hand-crafted vectors -- no ML model
needed, this is pure numeric behavior (add/search/persist/reload).
"""

from app.rag.vector_store import FAISSVectorStore


def test_add_and_search(tmp_path):
    store = FAISSVectorStore(tmp_path / "index.faiss", dimension=4)
    store.add_batch(["a", "b", "c"], [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])

    results = store.search([1, 0, 0, 0], top_k=1)

    assert results[0][0] == "a"
    assert results[0][1] > 0.99  # cosine similarity ~1.0 for an identical vector


def test_search_returns_best_matches_first(tmp_path):
    store = FAISSVectorStore(tmp_path / "index.faiss", dimension=4)
    store.add_batch(
        ["exact", "close", "far"],
        [[1, 0, 0, 0], [0.9, 0.1, 0, 0], [0, 0, 0, 1]],
    )

    results = store.search([1, 0, 0, 0], top_k=3)

    assert [r[0] for r in results] == ["exact", "close", "far"]
    assert results[0][1] >= results[1][1] >= results[2][1]


def test_search_empty_index_returns_empty(tmp_path):
    store = FAISSVectorStore(tmp_path / "index.faiss", dimension=4)
    assert store.search([1, 0, 0, 0], top_k=5) == []


def test_count(tmp_path):
    store = FAISSVectorStore(tmp_path / "index.faiss", dimension=4)
    assert store.count() == 0
    store.add_batch(["a", "b"], [[1, 0, 0, 0], [0, 1, 0, 0]])
    assert store.count() == 2


def test_persistence_and_reload(tmp_path):
    index_path = tmp_path / "index.faiss"
    store1 = FAISSVectorStore(index_path, dimension=4)
    store1.add_batch(["a", "b"], [[1, 0, 0, 0], [0, 1, 0, 0]])
    store1.save()

    # Fresh instance, same path -- simulates a process restart.
    store2 = FAISSVectorStore(index_path, dimension=4)

    assert store2.count() == 2
    results = store2.search([1, 0, 0, 0], top_k=1)
    assert results[0][0] == "a"


def test_top_k_larger_than_index_size_does_not_error(tmp_path):
    store = FAISSVectorStore(tmp_path / "index.faiss", dimension=4)
    store.add_batch(["a"], [[1, 0, 0, 0]])

    results = store.search([1, 0, 0, 0], top_k=10)

    assert len(results) == 1


def test_add_batch_with_empty_list_is_noop(tmp_path):
    store = FAISSVectorStore(tmp_path / "index.faiss", dimension=4)
    store.add_batch([], [])
    assert store.count() == 0
