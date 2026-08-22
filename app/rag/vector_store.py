"""
FAISSVectorStore: the only VectorStore implementation. Persists both the
FAISS index itself and the chunk_id row-mapping (FAISS indexes vectors by
integer row position, not by our string chunk_ids) to disk, so a fresh
process pointed at the same path picks up everything a previous run
added -- verified end-to-end, see docs/architecture.md.

Uses IndexFlatIP (exact inner-product search). Combined with the
embedding provider's L2-normalized vectors, inner product is
mathematically equivalent to cosine similarity. IndexFlatIP does exact
(not approximate) search -- appropriate for a personal document
collection (thousands of chunks, not millions); an approximate index
(IVF/HNSW) would trade a small accuracy loss for speed at a scale this
project doesn't need.

No vector deletion/update: FAISS's flat index doesn't support removing
individual vectors without rebuilding. Document updates are handled one
level up, in app/rag/ingest.py, by superseding the old document's
metadata row (excluded from retrieval) rather than physically removing
its vectors -- see that module's docstring.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.rag.base import VectorStore


class FAISSVectorStore(VectorStore):
    def __init__(self, index_path: str | Path, dimension: int) -> None:
        import faiss  # deferred: only needed once a vector store is actually constructed

        self._faiss = faiss
        self._index_path = Path(index_path)
        self._ids_path = self._index_path.with_suffix(self._index_path.suffix + ".ids.json")
        self._dimension = dimension
        self._chunk_ids: list[str] = []

        if self._index_path.exists():
            self._index = faiss.read_index(str(self._index_path))
            if self._ids_path.exists():
                self._chunk_ids = json.loads(self._ids_path.read_text(encoding="utf-8"))
        else:
            self._index = faiss.IndexFlatIP(dimension)

    def add_batch(self, chunk_ids: list[str], vectors: list[list[float]]) -> None:
        if not chunk_ids:
            return
        import numpy as np

        arr = np.array(vectors, dtype="float32")
        self._index.add(arr)
        self._chunk_ids.extend(chunk_ids)

    def search(self, query_vector: list[float], top_k: int) -> list[tuple[str, float]]:
        if self._index.ntotal == 0 or top_k <= 0:
            return []
        import numpy as np

        arr = np.array([query_vector], dtype="float32")
        k = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(arr, k)

        results: list[tuple[str, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self._chunk_ids[idx], float(score)))
        return results

    def count(self) -> int:
        return self._index.ntotal

    def save(self) -> None:
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        self._faiss.write_index(self._index, str(self._index_path))
        self._ids_path.write_text(json.dumps(self._chunk_ids), encoding="utf-8")
