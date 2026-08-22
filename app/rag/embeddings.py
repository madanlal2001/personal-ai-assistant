"""
LocalEmbeddingProvider: sentence-transformers running locally, CPU-only.

Model choice: all-MiniLM-L6-v2. Chosen because it's small (~80MB, 384
dimensions), fast enough for CPU-only inference (embedding is not the
bottleneck relative to LLM inference -- measured, see
docs/architecture.md), and is one of the most widely validated
general-purpose sentence embedding models available with no license
restrictions. A larger embedding model was not used: this is a
zero-cost personal project, not a benchmark-chasing exercise, and
MiniLM's quality is adequate for retrieval over a personal document
collection.

Vectors are L2-normalized (normalize_embeddings=True) so that FAISS
inner-product search (IndexFlatIP) is equivalent to cosine similarity --
see app/rag/vector_store.py.

No paid API, no network calls at embedding time (the model is downloaded
once from Hugging Face Hub on first use and cached locally by
sentence-transformers/huggingface_hub; after that, everything is local).
"""

from __future__ import annotations

from app.rag.base import EmbeddingProvider

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class LocalEmbeddingProvider(EmbeddingProvider):
    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        from sentence_transformers import SentenceTransformer  # heavy import, deferred to construction time

        self._model_name = model_name
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        # show_progress_bar=False matters beyond cosmetics: sentence-transformers'
        # tqdm bar redraws with bare \r, and since embed() runs on every single
        # chat turn (Agent always attempts retrieval, see app/core/agent.py),
        # an unsuppressed bar interleaves with the CLI's input() prompt redraw
        # and visibly corrupts the terminal (observed: repeated "you> you> you>").
        vectors = self._model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        )
        return vectors.tolist()

    @property
    def dimension(self) -> int:
        return self._model.get_embedding_dimension()

    @property
    def model_name(self) -> str:
        return self._model_name
