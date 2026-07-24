from abc import ABC, abstractmethod
from typing import Sequence, List
from app.core.chunk import Chunk
from app.core.query import Query


class BaseRanker(ABC):
    @abstractmethod
    def rank(self, chunks: Sequence[Chunk], query: Query) -> List[Chunk]:
        """Rank chunks by relevance given a query."""
        raise NotImplementedError
