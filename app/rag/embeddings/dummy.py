import hashlib
from typing import List, Sequence
from app.core.chunk import Chunk
from app.core.interfaces.embedding_provider import EmbeddingProvider


class DummyEmbeddingProvider(EmbeddingProvider):
    """Dummy embedding provider for development/testing.
    
    Generates simple deterministic embeddings based on text hash
    without requiring an actual embedding service.
    """

    def __init__(self, embedding_dim: int = 384):
        self.embedding_dim = embedding_dim

    def embed_chunks(self, chunks: Sequence[Chunk]) -> List[List[float]]:
        return [self.embed_text(chunk.text) for chunk in chunks]

    def embed_text(self, text: str) -> List[float]:
        # Generate a deterministic embedding from text hash
        if not text:
            return [0.0] * self.embedding_dim

        # Use SHA256 to get a deterministic hash
        text_normalized = (text or "").strip().lower()
        hash_digest = hashlib.sha256(text_normalized.encode()).digest()

        # Convert hash to vector (simple approach: use hash bytes as float values)
        embedding = []
        for i in range(self.embedding_dim):
            byte_idx = i % len(hash_digest)
            # Normalize byte value to [-1, 1]
            value = (hash_digest[byte_idx] / 127.5) - 1.0
            embedding.append(value)

        # Simple normalization to unit length
        magnitude = sum(x * x for x in embedding) ** 0.5
        if magnitude > 0:
            embedding = [x / magnitude for x in embedding]

        return embedding
