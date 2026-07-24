from typing import Sequence, Dict, Any
from app.core.chunk import Chunk
from app.core.interfaces.vector_store import VectorStore


class InMemoryVectorStore(VectorStore):
    """Simple in-memory vector store for development/testing.
    
    Stores vectors in memory and does basic similarity search without
    requiring Chroma or external dependencies.
    """

    def __init__(self):
        self.vectors: Dict[str, Sequence[float]] = {}
        self.metadata_store: Dict[str, Dict[str, Any]] = {}

    def add(self, chunk_id: str, vector: Sequence[float], metadata: Dict[str, Any]) -> None:
        self.vectors[chunk_id] = vector
        self.metadata_store[chunk_id] = metadata

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int = 5,
        filters: Dict[str, Any] | None = None,
    ) -> Sequence[Dict[str, Any]]:
        if not query_vector or not self.vectors:
            return []

        # Simple cosine similarity
        candidates = []
        for chunk_id, vector in self.vectors.items():
            score = self._cosine_similarity(query_vector, vector)
            metadata = self.metadata_store.get(chunk_id, {})
            candidates.append(
                {
                    "id": chunk_id,
                    "score": score,
                    "text": metadata.get("text", ""),
                    "metadata": metadata or {},
                }
            )

        # Sort by score descending and take top_k
        candidates.sort(key=lambda x: x["score"], reverse=True)
        return candidates[:top_k]

    def delete(self, chunk_id: str) -> None:
        self.vectors.pop(chunk_id, None)
        self.metadata_store.pop(chunk_id, None)

    def count(self) -> int:
        return len(self.vectors)

    @staticmethod
    def _cosine_similarity(vec1: Sequence[float], vec2: Sequence[float]) -> float:
        if len(vec1) != len(vec2):
            return 0.0
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        magnitude1 = sum(a * a for a in vec1) ** 0.5
        magnitude2 = sum(b * b for b in vec2) ** 0.5
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0
        return dot_product / (magnitude1 * magnitude2)

    def get_all_chunks(self) -> list:
        chunks = []
        for chunk_id, metadata in self.metadata_store.items():
            chunks.append({
                "id": chunk_id,
                "text": metadata.get("text", ""),
                "metadata": metadata or {},
            })
        return chunks

