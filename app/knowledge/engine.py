"""KnowledgeEngine: orchestrates retrieval, ranking, and reranking."""

import time
import logging
from typing import List, Dict, Any, Optional

from app.core.query import Query
from app.core.chunk import Chunk
from app.core.retrieval_result import RetrievalResult
from app.core.interfaces.retriever import BaseRetriever
from app.core.interfaces.ranker import BaseRanker
from app.core.interfaces.reranker import BaseReranker
from app.knowledge.rerankers.rerankers import NoOpReranker

from app.knowledge.retrieval_pipeline import (
    MetadataFilter,
    ChunkConsolidator,
    ContextWindowExpander,
    MMRDiversifier,
    AdaptiveTopK,
    QualityFilter,
)

logger = logging.getLogger(__name__)


class KnowledgeEngine:
    """Orchestrates the full retrieval pipeline:
    1. Retrieve candidates from one or more retrievers (dense + sparse).
    2. Apply metadata-aware ContextRanker scoring.
    3. Apply optional cross-encoder Reranker over the top-N candidates.
    """

    def __init__(
        self,
        retrievers: List[BaseRetriever],
        ranker: BaseRanker,
        reranker: Optional[BaseReranker] = None,
        rerank_top_n: int = 30,
        final_top_k: int = 5,
        use_adaptive_top_k: bool = False,
    ):
        self.retrievers = retrievers
        self.ranker = ranker
        self.reranker = reranker or NoOpReranker()
        self.rerank_top_n = rerank_top_n
        self.final_top_k = final_top_k
        self.use_adaptive_top_k = use_adaptive_top_k

        # Decomposed step classes
        self.metadata_filter = MetadataFilter()
        self.chunk_consolidator = ChunkConsolidator()
        self.context_window_expander = ContextWindowExpander(self.chunk_consolidator)
        self.mmr_diversifier = MMRDiversifier()
        self.adaptive_top_k = AdaptiveTopK()
        self.quality_filter = QualityFilter()

    def retrieve(self, query: Query) -> RetrievalResult:
        start_time = time.perf_counter()

        # --- Stage 1: collect candidates from all retrievers ---
        all_candidates: Dict[str, Chunk] = {}
        for retriever in self.retrievers:
            for chunk in retriever.retrieve(query):
                all_candidates[chunk.id] = chunk

        total_candidates = len(all_candidates)

        # --- Stage 2: metadata filter ---
        filtered_chunks = self.metadata_filter.filter(list(all_candidates.values()), query.filters)
        filtered_count = len(filtered_chunks)

        # --- Stage 3: context ranking (metadata-boosted scoring) ---
        ranked_chunks = self.ranker.rank(filtered_chunks, query)

        # Consolidate adjacent chunks from the same document to avoid fragmentation
        consolidated_chunks = self.chunk_consolidator.consolidate(ranked_chunks)

        # Apply pre-reranking Quality Filter Gate
        clean_candidates = self.quality_filter.filter(consolidated_chunks)

        # Determine effective max_results (respects query.max_results)
        max_results = query.max_results if query.max_results else self.final_top_k
        context_top_n = min(self.rerank_top_n, len(clean_candidates))
        rerank_candidates = clean_candidates[:context_top_n]

        # --- Stage 4: reranking (cross-encoder or NoOp) ---
        reranked = self.reranker.rerank(rerank_candidates, query, top_k=max_results)

        # Apply Window Context Expansion to pull in adjacent chunks for complete recall
        expanded_chunks = self.context_window_expander.expand(reranked, self.retrievers)

        # Apply MMR Diversification to avoid semantic redundancy and cover different sections
        diversified_chunks = self.mmr_diversifier.diversify(expanded_chunks)

        # Apply Adaptive Top-K to drop noisy chunks based on score differences
        if self.use_adaptive_top_k:
            diversified_chunks = self.adaptive_top_k.apply(diversified_chunks)

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        metadata: Dict[str, Any] = {
            "total_candidates": total_candidates,
            "after_filter": filtered_count,
            "after_rank": len(ranked_chunks),
            "after_rerank": len(reranked),
            "after_diversity": len(diversified_chunks),
            "retriever_count": len(self.retrievers),
            "reranker": type(self.reranker).__name__,
            "elapsed_ms": round(elapsed_ms, 2),
        }

        return RetrievalResult(
            query=query,
            chunks=diversified_chunks,
            total_candidates=total_candidates,
            elapsed_ms=elapsed_ms,
            metadata=metadata,
        )
