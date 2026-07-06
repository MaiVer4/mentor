from typing import Sequence, List
from app.core.chunk import Chunk
from .provider import EmbeddingProvider


class OpenAIEmbeddingProvider(EmbeddingProvider):
    def embed_chunks(self, chunks: Sequence[Chunk]) -> List[List[float]]:
        raise NotImplementedError("OpenAI provider not implemented yet")

    def embed_text(self, text: str) -> List[float]:
        raise NotImplementedError("OpenAI provider not implemented yet")
