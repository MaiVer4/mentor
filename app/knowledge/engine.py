import time
from typing import List, Dict, Any
from app.core.query import Query
from app.core.chunk import Chunk
from app.core.retrieval_result import RetrievalResult
from app.knowledge.retrievers.base import BaseRetriever
from app.knowledge.rankers.context import ContextRanker


class KnowledgeEngine:
    def __init__(self, retrievers: List[BaseRetriever], ranker: ContextRanker):
        self.retrievers = retrievers
        self.ranker = ranker

    def retrieve(self, query: Query) -> RetrievalResult:
        start_time = time.perf_counter()

        all_candidates: Dict[str, Chunk] = {}
        for retriever in self.retrievers:
            for chunk in retriever.retrieve(query):
                all_candidates[chunk.id] = chunk

        total_candidates = len(all_candidates)
        filtered_chunks = self._apply_filters(list(all_candidates.values()), query.filters)
        filtered_count = len(filtered_chunks)
        ranked_chunks = self.ranker.rank(filtered_chunks, query)[: query.max_results]

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        metadata: Dict[str, Any] = {
            "total_candidates": total_candidates,
            "after_filter": filtered_count,
            "retriever_count": len(self.retrievers),
        }

        return RetrievalResult(
            query=query,
            chunks=ranked_chunks,
            total_candidates=total_candidates,
            elapsed_ms=elapsed_ms,
            metadata=metadata,
        )

    def _apply_filters(self, chunks: List[Chunk], filters: Dict[str, Any]) -> List[Chunk]:
        if not filters:
            return chunks

        results: List[Chunk] = []
        for chunk in chunks:
            if all(chunk.metadata.get(key) == value for key, value in filters.items()):
                results.append(chunk)
        return results
