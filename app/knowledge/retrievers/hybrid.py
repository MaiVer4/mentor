from typing import List
from app.core.query import Query
from app.core.chunk import Chunk
from .base import BaseRetriever


class HybridRetriever(BaseRetriever):
    def __init__(self, retrievers: List[BaseRetriever]):
        self.retrievers = retrievers

    def retrieve(self, query: Query) -> List[Chunk]:
        merged: dict[str, Chunk] = {}
        for retriever in self.retrievers:
            for chunk in retriever.retrieve(query):
                merged[chunk.id] = chunk
        return list(merged.values())
