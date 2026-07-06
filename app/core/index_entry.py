from dataclasses import dataclass
from datetime import datetime


@dataclass(slots=True)
class IndexEntry:
    chunk_id: str
    embedding_model: str
    embedding_dimension: int
    source_hash: str
    indexed_at: datetime
    vector_store: str

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "embedding_model": self.embedding_model,
            "embedding_dimension": self.embedding_dimension,
            "source_hash": self.source_hash,
            "indexed_at": self.indexed_at.isoformat(),
            "vector_store": self.vector_store,
        }
