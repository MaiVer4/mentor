from abc import ABC, abstractmethod
from typing import List, Sequence
from app.core.chunk import Chunk
from app.core.query import Query


class BaseReranker(ABC):
    @abstractmethod
    def rerank(self, chunks: Sequence[Chunk], query: Query, top_k: int) -> List[Chunk]:
        """Rerank *chunks* and return the best *top_k*."""
        raise NotImplementedError
