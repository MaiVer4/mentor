from abc import ABC, abstractmethod
from typing import Sequence, List
from app.core.chunk import Chunk


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed_chunks(self, chunks: Sequence[Chunk]) -> List[List[float]]:
        raise NotImplementedError

    @abstractmethod
    def embed_text(self, text: str) -> List[float]:
        raise NotImplementedError
