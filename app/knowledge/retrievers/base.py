from abc import ABC, abstractmethod
from typing import List
from app.core.query import Query
from app.core.chunk import Chunk


class BaseRetriever(ABC):
    @abstractmethod
    def retrieve(self, query: Query) -> List[Chunk]:
        raise NotImplementedError
