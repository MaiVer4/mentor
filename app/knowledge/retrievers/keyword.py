"""Keyword / BM25 retriever.

Implements Okapi BM25 for lexical search over chunks stored in the vector store.
No external dependencies \u2014 the BM25 scoring is implemented from scratch using
pure Python so it works even in constrained environments.

The retriever loads all chunks from the vector store on its first call and
caches the inverted index in memory. Call ``invalidate_cache()`` after a
re-indexing to force a refresh.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional

from app.core.chunk import Chunk
from app.core.query import Query
from app.core.metadata import coerce_to_str
from app.core.interfaces.vector_store import VectorStore
from app.core.interfaces.retriever import BaseRetriever


def _tokenize(value: object) -> list:
    """Lower-case word tokenizer. Accepts any type — never raises."""
    text = coerce_to_str(value)
    return re.findall(r"[a-záéíóúüñ\w]+", text.lower())


class KeywordRetriever(BaseRetriever):
    """BM25 lexical retriever over all chunks in the vector store.

    Args:
        vector_store: The backing store to fetch all chunks from.
        top_k:        Maximum number of results to return.
        k1:           BM25 term saturation parameter (default 1.5).
        b:            BM25 length normalization parameter (default 0.75).
    """

    def __init__(
        self,
        vector_store: VectorStore,
        top_k: int = 20,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._vector_store = vector_store
        self._top_k = top_k
        self._k1 = k1
        self._b = b

        # Lazy-loaded index
        self._corpus: Optional[List[Dict]] = None          # raw chunk dicts
        self._tf: Optional[List[Counter]] = None           # per-doc term freq
        self._idf: Optional[Dict[str, float]] = None       # inverse doc freq
        self._avg_dl: float = 0.0                          # avg document length

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(self, query: Query) -> List[Chunk]:
        self._build_index_if_needed()
        if not self._corpus:
            return []

        query_tokens = _tokenize(query.text)
        if not query_tokens:
            return []

        scores = self._bm25_scores(query_tokens)

        # Sort descending by score, keep top_k non-zero results
        ranked = sorted(
            ((score, idx) for idx, score in enumerate(scores) if score > 0),
            reverse=True,
        )[: self._top_k]

        from app.core.metadata import normalize_breadcrumbs
        chunks = []
        for score, idx in ranked:
            raw = self._corpus[idx]
            meta = dict(raw.get("metadata", {}))
            meta["score"] = score
            raw_breadcrumbs = meta.get("breadcrumbs", "")
            breadcrumbs = normalize_breadcrumbs(raw_breadcrumbs)
            chunk = Chunk(
                id=raw["id"],
                document_id=meta.get("document_id", raw["id"]),
                text=raw["text"],
                path=meta.get("path", ""),
                breadcrumbs=breadcrumbs,
                metadata=meta,
            )
            chunks.append(chunk)

        return chunks

    def invalidate_cache(self) -> None:
        """Clear the in-memory index so it is rebuilt on next query."""
        self._corpus = None
        self._tf = None
        self._idf = None
        self._avg_dl = 0.0

    # ------------------------------------------------------------------
    # Index construction
    # ------------------------------------------------------------------

    def _build_index_if_needed(self) -> None:
        if self._corpus is not None:
            return
        try:
            self._corpus = self._vector_store.get_all_chunks()
        except Exception:
            self._corpus = []

        if not self._corpus:
            return

        self._tf = []
        total_len = 0
        df: Dict[str, int] = defaultdict(int)

        for raw in self._corpus:
            tokens = _tokenize(raw.get("text", ""))
            tf = Counter(tokens)
            self._tf.append(tf)
            total_len += len(tokens)
            for term in set(tokens):
                df[term] += 1

        n = len(self._corpus)
        self._avg_dl = total_len / n if n > 0 else 0.0

        # IDF with smoothing (BM25+)
        self._idf = {
            term: math.log((n - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    # ------------------------------------------------------------------
    # BM25 scoring
    # ------------------------------------------------------------------

    def _bm25_scores(self, query_tokens: List[str]) -> List[float]:
        k1, b, avg_dl = self._k1, self._b, self._avg_dl
        n = len(self._corpus)
        scores = [0.0] * n

        for term in query_tokens:
            idf = self._idf.get(term, 0.0)
            if idf <= 0:
                continue
            for idx, tf_doc in enumerate(self._tf):
                freq = tf_doc.get(term, 0)
                if freq == 0:
                    continue
                dl = sum(tf_doc.values())
                numerator = freq * (k1 + 1)
                denominator = freq + k1 * (1 - b + b * dl / max(avg_dl, 1))
                scores[idx] += idf * (numerator / denominator)

        return scores
