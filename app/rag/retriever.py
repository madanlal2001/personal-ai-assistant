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

NAMED DOCUMENTS: when a question names one indexed document ("the
Mclinden paper", "report.pdf"), only that document is searched and the
threshold is skipped -- the user already said where to look. Broad
questions ("what is it about?", "main conclusions?") resemble no single
passage, so those also get the document's opening (title/abstract) or
its conclusion/discussion section.
"""

from __future__ import annotations

import math
import re

from app.rag.base import Chunk, DocumentMetadata, EmbeddingProvider, Retriever, RetrievedChunk, VectorStore
from app.rag.document_store import RAGDocumentStore

DEFAULT_SCORE_THRESHOLD = 0.3

# Minimum score reported for passages of a document the user named. Not a
# similarity: naming the document is itself strong evidence of relevance,
# and this clears LocalContextManager's "authoritative" bar (0.5) so the
# model answers from the passages instead of trying file_tool on a PDF.
NAMED_DOCUMENT_MIN_SCORE = 0.6

# Too common in file names to identify one document.
_GENERIC_NAME_WORDS = frozenset({
    "project", "notes", "paper", "report", "document", "summary", "final", "draft", "thesis",
    "review", "article", "research", "study", "refrigerant", "refrigerants", "malformed",
})
# Weight of exact-word matches next to cosine similarity. Passages on one
# topic all score much alike by meaning; words like "critical temperature"
# are what separate the right one.
KEYWORD_WEIGHT = 0.3
RERANK_CANDIDATES = 30

_OVERVIEW_PATTERN = re.compile(
    r"\b(?:about|summar(?:y|i[sz]e)|overview|abstract|main (?:idea|points?|topic)|purpose|objectives?)\b", re.IGNORECASE)
_CONCLUSION_PATTERN = re.compile(
    r"\b(?:conclu\w+|findings?|main results?|takeaways?)\b", re.IGNORECASE)
_CONCLUSION_HEADING = re.compile(
    r"^\s*(?:\d+\.?\s*)?(?:conclusions?|concluding remarks|summary|discussion|summary and conclusions?)\s*$",
    re.IGNORECASE | re.MULTILINE)


def _keywords(text: str) -> set[str]:
    # Crude singular form, so "temperatures" matches "temperature".
    return {w[:-1] if w.endswith("s") and len(w) > 3 else w for w in re.findall(r"[a-z0-9]+", text.lower())}


def keyword_scores(query: str, chunks: list[Chunk]) -> dict[str, float]:
    """Share of the query's words each chunk contains, 0 to 1, weighted so
    that words rare in this document count most and filler counts little."""
    chunk_words = {c.chunk_id: _keywords(c.text) for c in chunks}
    weights = {}
    for word in _keywords(query):
        found_in = sum(word in words for words in chunk_words.values())
        if found_in:
            weights[word] = math.log((len(chunks) + 1) / found_in)
    total = sum(weights.values())
    if not total:
        return {chunk_id: 0.0 for chunk_id in chunk_words}
    return {cid: sum(w for word, w in weights.items() if word in words) / total for cid, words in chunk_words.items()}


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

        named = self._named_document(query)
        if named is not None:
            topic = self._without_document_name(query, named)
            query_vector = self._embedding_provider.embed([topic])[0]
            return self._retrieve_from_document(query, topic, query_vector, named, top_k)

        query_vector = self._embedding_provider.embed([query])[0]
        # Over-fetch: some candidates belong to superseded documents, and
        # the best passage by keywords may not be in the first top_k by
        # meaning when several documents cover the same topic.
        raw_results = self._vector_store.search(query_vector, max(top_k * 2, RERANK_CANDIDATES))

        results: list[RetrievedChunk] = []
        for chunk_id, score in raw_results:
            if score < self._score_threshold:
                continue
            chunk, document = self._document_store.get_chunk_with_document(chunk_id)
            if chunk is None or document is None or not document.active:
                continue
            results.append(RetrievedChunk(chunk=chunk, document=document, score=score))

        # Keywords only reorder passages that already passed the threshold;
        # the reported score stays the plain cosine similarity.
        keywords = keyword_scores(query, [r.chunk for r in results])
        results.sort(key=lambda r: r.score + KEYWORD_WEIGHT * keywords[r.chunk.chunk_id], reverse=True)
        return results[:top_k]

    def _named_document(self, query: str) -> DocumentMetadata | None:
        """The single active document the query names, or None if it names
        none or could mean several."""
        text = query.lower()
        documents = self._document_store.list_active_documents()
        exact = [d for d in documents if d.filename.lower() in text]
        if exact:
            return exact[0] if len(exact) == 1 else None

        words = set(re.findall(r"[a-z]+", text))
        matches = [
            d for d in documents
            if any(
                len(w) >= 5 and w not in _GENERIC_NAME_WORDS and w in words
                for w in re.findall(r"[a-z]+", d.filename.rsplit(".", 1)[0].lower())
            )
        ]
        return matches[0] if len(matches) == 1 else None

    @staticmethod
    def _without_document_name(query: str, document: DocumentMetadata) -> str:
        """The question minus the document's name. The name says where to
        look, not what for; left in, it favours passages with the author's
        name or the word "paper" over the one with the answer."""
        text = re.sub(re.escape(document.filename), " ", query, flags=re.IGNORECASE)
        stem_words = re.findall(r"[a-z]+|\d+", document.filename.rsplit(".", 1)[0].lower())
        names = [re.escape(w) for w in stem_words if w not in _GENERIC_NAME_WORDS]
        text = re.sub(r"\b(?:" + "|".join([*names, "paper", "pdf", "document", "article"]) + r")\b",
                      " ", text, flags=re.IGNORECASE)
        text = " ".join(text.split())
        return text if len(re.findall(r"[A-Za-z]{3,}", text)) >= 2 else query

    def _retrieve_from_document(
        self, query: str, topic: str, query_vector: list[float], document: DocumentMetadata, top_k: int
    ) -> list[RetrievedChunk]:
        chunks = self._document_store.get_chunks_for_document(document.document_id)
        by_id = {c.chunk_id: c for c in chunks}
        ranked = [
            (by_id[chunk_id], score)
            for chunk_id, score in self._vector_store.search(query_vector, self._vector_store.count())
            if chunk_id in by_id
        ]
        scores = {c.chunk_id: score for c, score in ranked}
        keywords = keyword_scores(topic, chunks)
        ranked.sort(key=lambda pair: pair[1] + KEYWORD_WEIGHT * keywords[pair[0].chunk_id], reverse=True)

        chosen: list[Chunk] = []
        if _CONCLUSION_PATTERN.search(query):
            headings = [i for i, c in enumerate(chunks) if _CONCLUSION_HEADING.search(c.text)]
            if headings:
                chosen += chunks[headings[-1]: headings[-1] + 2]
            chosen += chunks[:2]
        elif _OVERVIEW_PATTERN.search(query):
            chosen += chunks[:2]
        chosen += [c for c, _ in ranked]

        unique = list({c.chunk_id: c for c in chosen}.values())[:top_k]
        return [
            RetrievedChunk(
                chunk=c, document=document,
                score=max(scores.get(c.chunk_id, 0.0), NAMED_DOCUMENT_MIN_SCORE),
            )
            for c in unique
        ]
