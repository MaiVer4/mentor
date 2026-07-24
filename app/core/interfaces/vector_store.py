from abc import ABC, abstractmethod
from typing import Sequence, Dict, Any
from app.core.chunk import Chunk


class VectorStore(ABC):
    @abstractmethod
    def add(self, chunk_id: str, vector: Sequence[float], metadata: Dict[str, Any]) -> None:
        raise NotImplementedError

    def add_chunks(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        for chunk, vector in zip(chunks, embeddings):
            self.add(chunk.id, vector, {
                **chunk.metadata,
                "path": chunk.path,
                "breadcrumbs": chunk.breadcrumbs,
                "document_id": chunk.document_id,
                "text": chunk.text,
            })

    @abstractmethod
    def search(
        self,
        query_vector: Sequence[float],
        top_k: int = 5,
        filters: Dict[str, Any] | None = None,
    ) -> Sequence[Dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def delete(self, chunk_id: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def count(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def get_all_chunks(self) -> list:
        """Return all stored chunks as a list of dicts with keys: id, text, metadata."""
        raise NotImplementedError
