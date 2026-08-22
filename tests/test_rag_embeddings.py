"""
Most tests here exercise the EmbeddingProvider interface contract via
FakeEmbeddingProvider (fast, deterministic, no model download/load).
One real test at the bottom loads the actual LocalEmbeddingProvider to
prove the real implementation genuinely works -- accepted as the one
slow test in this file (~10s model load) since RAG's correctness
depends on it doing so.
"""

from tests.fakes import FakeEmbeddingProvider


def test_embed_returns_one_vector_per_text():
    provider = FakeEmbeddingProvider(dimension=16)
    vectors = provider.embed(["hello world", "another text", "a third one"])

    assert len(vectors) == 3
    assert all(len(v) == 16 for v in vectors)


def test_embed_empty_input_returns_empty_list():
    provider = FakeEmbeddingProvider(dimension=16)
    assert provider.embed([]) == []


def test_embed_is_deterministic():
    provider = FakeEmbeddingProvider(dimension=16)
    v1 = provider.embed(["the same text"])[0]
    v2 = provider.embed(["the same text"])[0]
    assert v1 == v2


def test_dimension_property_matches_vectors():
    provider = FakeEmbeddingProvider(dimension=24)
    assert provider.dimension == 24
    assert len(provider.embed(["x"])[0]) == 24


def test_similar_texts_score_higher_than_dissimilar():
    import math

    provider = FakeEmbeddingProvider(dimension=32)
    a, b, c = provider.embed(
        ["the favorite color is teal", "my favorite color is teal too", "completely unrelated statistics topic"]
    )

    def cosine(x, y):
        return sum(xi * yi for xi, yi in zip(x, y))  # already normalized

    assert cosine(a, b) > cosine(a, c)


def test_real_local_embedding_provider_produces_normalized_vectors():
    from app.rag.embeddings import LocalEmbeddingProvider

    provider = LocalEmbeddingProvider()
    vectors = provider.embed(["What is my favorite color?", "The sky is blue."])

    assert len(vectors) == 2
    assert len(vectors[0]) == provider.dimension == 384
    norm = sum(x * x for x in vectors[0]) ** 0.5
    assert abs(norm - 1.0) < 1e-4  # normalize_embeddings=True
