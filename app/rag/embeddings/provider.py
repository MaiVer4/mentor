from abc import ABC, abstractmethod
from typing import Sequence, List
from app.core.chunk import Chunk
from app.core.errors import EmbeddingProviderError


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed_chunks(self, chunks: Sequence[Chunk]) -> List[List[float]]:
        raise NotImplementedError

    @abstractmethod
    def embed_text(self, text: str) -> List[float]:
        raise NotImplementedError


class FallbackEmbeddingProvider(EmbeddingProvider):
    def __init__(self, providers: List[EmbeddingProvider]):
        if not providers:
            raise EmbeddingProviderError("No embedding providers were provided for fallback.")
        self.providers = providers

    def embed_chunks(self, chunks: Sequence[Chunk]) -> List[List[float]]:
        last_error: Exception | None = None
        for provider in self.providers:
            try:
                return provider.embed_chunks(chunks)
            except Exception as exc:
                last_error = exc
        raise EmbeddingProviderError(
            f"All embedding providers failed. Last error: {last_error}"
        ) from last_error

    def embed_text(self, text: str) -> List[float]:
        last_error: Exception | None = None
        for provider in self.providers:
            try:
                return provider.embed_text(text)
            except Exception as exc:
                last_error = exc
        raise EmbeddingProviderError(
            f"All embedding providers failed. Last error: {last_error}"
        ) from last_error
