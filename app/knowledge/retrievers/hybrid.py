"""Hybrid retriever using Reciprocal Rank Fusion (RRF).

Combines multiple ranked result lists (e.g. dense vector search + BM25) into
a single unified ranking without requiring score normalization.

Reference: Cormack, Clarke & Buettcher (2009) \u2014 Reciprocal Rank Fusion
outperforms Condorcet and individual Rank Learning methods.
"""

from __future__ import annotations

from typing import Dict, List

from app.core.chunk import Chunk
from app.core.query import Query
from app.core.interfaces.retriever import BaseRetriever

# Default RRF constant. Higher k penalizes lower-ranked results less aggressively.
_RRF_K = 60


class HybridRetriever(BaseRetriever):
    """Merges ranked lists from multiple retrievers using RRF.

    Args:
        retrievers: Ordered list of BaseRetriever instances. The first entry is
                    typically the dense (vector) retriever, subsequent entries
                    are sparse (BM25) or structural retrievers.
        top_k:      Maximum number of results to return after fusion.
        rrf_k:      RRF smoothing constant (default 60).
    """

    def __init__(
        self,
        retrievers: List[BaseRetriever],
        top_k: int = 20,
        rrf_k: int = _RRF_K,
        weights: List[float] | None = None,
    ) -> None:
        self.retrievers = retrievers
        self._top_k = top_k
        self._rrf_k = rrf_k
        self.weights = weights

    def retrieve(self, query: Query) -> List[Chunk]:
        # 1. Collect ranked lists from all retrievers using an extended candidate limit
        q_extended = Query(
            text=query.text,
            filters=query.filters,
            max_results=max(self._top_k, query.max_results * 6)
        )
        all_lists: List[List[Chunk]] = [
            retriever.retrieve(q_extended) for retriever in self.retrievers
        ]


        # 2. Apply Weighted Reciprocal Rank Fusion
        rrf_scores: Dict[str, float] = {}
        chunk_index: Dict[str, Chunk] = {}

        # Fallback to equal weights of 1.0 if not specified or counts mismatch
        active_weights = self.weights
        if not active_weights or len(active_weights) != len(self.retrievers):
            active_weights = [1.0] * len(self.retrievers)

        for retriever_idx, ranked_list in enumerate(all_lists):
            weight = active_weights[retriever_idx]
            for rank, chunk in enumerate(ranked_list, start=1):
                # Multiply by weight to scale the contribution of each retriever
                rrf_score = weight * (1.0 / (self._rrf_k + rank))
                rrf_scores[chunk.id] = rrf_scores.get(chunk.id, 0.0) + rrf_score
                if chunk.id not in chunk_index:
                    chunk_index[chunk.id] = chunk


        # 3. Sort by fused score (descending) and keep top_k
        sorted_ids = sorted(rrf_scores, key=rrf_scores.__getitem__, reverse=True)
        result = []
        for chunk_id in sorted_ids[: self._top_k]:
            chunk = chunk_index[chunk_id]
            rrf = rrf_scores[chunk_id]
            # Store RRF score in a dedicated field — never overwrite dense_score.
            # "score" is updated so downstream components (ContextRanker, PromptBuilder)
            # can use it as the base score; dense_score is left untouched.
            chunk.metadata["rrf_score"] = rrf
            chunk.metadata["score"] = rrf
            result.append(chunk)


        return result
