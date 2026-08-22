"""
LocalRetriever: the only Retriever implementation. Embeds the query,
searches the vector store, joins results back to real chunk text and
document metadata, and applies a relevance threshold.

The threshold is what actually implements "don't force RAG on every
request" (see docs/architecture.md): rather than a second keyword
heuristic guessing whether a query "looks like" a document question
(redundant when embeddings already measure semantic relevance directly),
Agent always calls retrieve() when a retriever is configured, and
irrelevant queries simply produce no results above threshold -- an empty
list, not low-relevance filler.

Score meaning and honesty: with L2-normalized embeddings and
IndexFlatIP, scores are cosine similarities, informally in [0, 1] for
this embedding model on natural-language text. This is a relevance
signal, not a correctness guarantee -- a high score means "semantically
similar wording," not "factually answers the question." See
docs/security.md.
"""

from __future__ import annotations

from app.rag.base import EmbeddingProvider, Retriever, RetrievedChunk, VectorStore
from app.rag.document_store import RAGDocumentStore

DEFAULT_SCORE_THRESHOLD = 0.3


class LocalRetriever(Retriever):
    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        document_store: RAGDocumentStore,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    ) -> None:
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store
        self._document_store = document_store
        self._score_threshold = score_threshold

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        if not query.strip() or top_k <= 0 or self._vector_store.count() == 0:
            return []

        query_vector = self._embedding_provider.embed([query])[0]
        # Over-fetch a little: some candidates may belong to a since-
        # superseded document version and get filtered out in the join
        # below, so asking for exactly top_k from FAISS could under-fill.
        raw_results = self._vector_store.search(query_vector, top_k * 2)

        results: list[RetrievedChunk] = []
        for chunk_id, score in raw_results:
            if score < self._score_threshold:
                continue
            chunk, document = self._document_store.get_chunk_with_document(chunk_id)
            if chunk is None or document is None or not document.active:
                continue
            results.append(RetrievedChunk(chunk=chunk, document=document, score=score))
            if len(results) >= top_k:
                break

        return results
