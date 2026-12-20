"""
Shared retriever used by every method configuration.

Implementation Specification section 3/4 requirements this satisfies:
- All configs share the same embedding model, index, data and ranking rules.
- chunk_id is stable and unique within a given corpus/chunking configuration.
- retrieve(query, corpus_id, top_k, exclude_chunk_ids) returns ranked NEW
  chunks, supporting stable de-duplication and a fixed ranking: for a given
  query the full similarity ranking is computed once and cached, so that
  Fixed-Query Iterative RAG's "keep pulling down the same original ranking"
  behaviour and Gap-Guided's "ranking for a new query" behaviour are both
  satisfied correctly, and index build time is not counted in per-question
  retrieval latency.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class DocumentChunk:
    corpus_id: str
    document_id: str
    chunk_id: str
    title: str
    text: str


class Retriever:
    """
    Real backend: sentence-transformers all-MiniLM-L6-v2 + FAISS inner-product
    search over L2-normalized embeddings (== cosine similarity).

    A FakeRetriever (see tests/) implements the same public interface
    (`rank`, `retrieve`, `chunk_by_id`) without any ML dependency, for the
    deterministic unit tests required by section 8 of the spec.
    """

    def __init__(self, chunks: list[DocumentChunk], embedding_model: str):
        self.chunks: list[DocumentChunk] = chunks
        self.chunk_by_id: dict[str, DocumentChunk] = {c.chunk_id: c for c in chunks}
        self.embedding_model_name = embedding_model
        self._query_rank_cache: dict[tuple[str, str], list[str]] = {}
        self._query_score_cache: dict[tuple[str, str], dict[str, float]] = {}

        self.index_build_time_s = None
        self._build_index()

    def _build_index(self):
        """Builds the shared FAISS index. Timed separately from retrieval."""
        import numpy as np
        import faiss
        from sentence_transformers import SentenceTransformer

        t0 = time.time()
        self.model = SentenceTransformer(self.embedding_model_name)
        texts = [c.text for c in self.chunks]
        embeddings = self.model.encode(
            texts, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        self._chunk_ids_in_index_order = [c.chunk_id for c in self.chunks]
        self.index_build_time_s = time.time() - t0

    def rank(self, query: str, corpus_id: str | None = None) -> list[str]:
        """
        Returns the FULL ranked list of chunk_ids for this query, most
        similar first, with ties broken by chunk_id for determinism. Cached
        per (query, corpus_id) so repeated calls (e.g. successive rounds of
        Fixed-Query Iterative RAG using the original query) reuse the same
        fixed ranking rather than recomputing it.
        """
        import numpy as np

        key = (query, corpus_id or "")
        if key in self._query_rank_cache:
            return self._query_rank_cache[key]

        q_emb = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
        scores, idxs = self.index.search(q_emb, len(self.chunks))
        scores = scores[0]
        idxs = idxs[0]

        candidates = []
        for score, idx in zip(scores, idxs):
            if idx < 0:
                continue
            chunk_id = self._chunk_ids_in_index_order[idx]
            if corpus_id is not None and self.chunk_by_id[chunk_id].corpus_id != corpus_id:
                continue
            candidates.append((float(score), chunk_id))

        # stable sort: score desc, then chunk_id asc for deterministic ties
        candidates.sort(key=lambda sc: (-sc[0], sc[1]))
        ranked_ids = [cid for _, cid in candidates]
        self._query_rank_cache[key] = ranked_ids
        self._query_score_cache[key] = {cid: score for score, cid in candidates}
        return ranked_ids

    def retrieve(
        self,
        query: str,
        corpus_id: str | None,
        top_k: int,
        exclude_chunk_ids: set[str] | None = None,
    ) -> list[dict]:
        """
        ranked_new_chunks = retrieve(query, corpus_id, top_k, exclude_chunk_ids)
        Returns up to top_k NEW chunks (not in exclude_chunk_ids), from the
        query's fixed full ranking, each as a dict with chunk_id, document_id,
        title, text, score. Does not recompute the ranking -- only filters it.
        """
        exclude_chunk_ids = exclude_chunk_ids or set()
        full_ranking = self.rank(query, corpus_id)
        scores = self._query_score_cache[(query, corpus_id or "")]
        results = []
        for chunk_id in full_ranking:
            if chunk_id in exclude_chunk_ids:
                continue
            if len(results) >= top_k:
                break
            c = self.chunk_by_id[chunk_id]
            results.append(
                {
                    "chunk_id": c.chunk_id,
                    "document_id": c.document_id,
                    "title": c.title,
                    "text": c.text,
                    "score": scores.get(chunk_id),
                }
            )
        return results
