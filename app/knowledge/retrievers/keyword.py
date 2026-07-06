from typing import List
from app.core.query import Query
from app.core.chunk import Chunk
from .base import BaseRetriever


class KeywordRetriever(BaseRetriever):
    def __init__(self, chunks: List[Chunk] | None = None):
        self.chunks = chunks or []

    def retrieve(self, query: Query) -> List[Chunk]:
        if not query.filters:
            return []

        results: List[Chunk] = []
        for chunk in self.chunks:
            if self._matches_filters(chunk, query.filters):
                results.append(chunk)
        return results

    def _matches_filters(self, chunk: Chunk, filters: dict) -> bool:
        for key, value in filters.items():
            if chunk.metadata.get(key) != value:
                return False
        return True
