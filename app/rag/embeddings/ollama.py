from typing import Sequence, List, Optional
from app.core.chunk import Chunk
from app.core.errors import EmbeddingProviderError
from app.core.interfaces.embedding_provider import EmbeddingProvider


class OllamaEmbeddingProvider(EmbeddingProvider):
    def __init__(
        self,
        endpoint: str = "http://localhost:11434",
        model: str = "nomic-embed-text",
    ):
        self.endpoint = endpoint.rstrip("/")
        self.model = model

    def embed_chunks(self, chunks: Sequence[Chunk]) -> List[List[float]]:
        return [self.embed_text(chunk.text) for chunk in chunks]

    def embed_text(self, text: str) -> List[float]:
        if not text:
            return []

        try:
            import httpx
        except ImportError as exc:
            raise EmbeddingProviderError(
                "httpx is required for OllamaEmbeddingProvider."
            ) from exc

        url = f"{self.endpoint}/api/embeddings"
        payload = {
            "model": self.model,
            "prompt": text,
        }

        try:
            with httpx.Client(timeout=30) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
                return data.get("embedding", [])
        except Exception as exc:
            raise EmbeddingProviderError(
                f"Ollama embedding request failed: {exc}. Endpoint={url}, model={self.model}"
            ) from exc
