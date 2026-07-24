from typing import Sequence, List, Optional
from app.core.chunk import Chunk
from app.core.errors import EmbeddingProviderError
from app.core.interfaces.embedding_provider import EmbeddingProvider


class OpenAIEmbeddingProvider(EmbeddingProvider):
    def __init__(
        self,
        api_key: Optional[str] = None,
        endpoint: str = "https://api.openai.com/v1/embeddings",
        model: str = "text-embedding-3-small",
    ):
        self.api_key = api_key
        self.endpoint = endpoint
        self.model = model

        if not self.api_key:
            raise EmbeddingProviderError("OPENAI_API_KEY is required for OpenAIEmbeddingProvider")

    def embed_chunks(self, chunks: Sequence[Chunk]) -> List[List[float]]:
        texts = [chunk.text for chunk in chunks]
        if not texts:
            return []
        return self._send_request(texts)

    def embed_text(self, text: str) -> List[float]:
        if not text:
            return []
        embeddings = self._send_request([text])
        return embeddings[0] if embeddings else []

    def _send_request(self, inputs: List[str]) -> List[List[float]]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "input": inputs,
        }

        try:
            import httpx
        except ImportError as exc:
            raise EmbeddingProviderError(
                "httpx is required for OpenAIEmbeddingProvider."
            ) from exc

        try:
            with httpx.Client(timeout=30) as client:
                response = client.post(self.endpoint, headers=headers, json=payload)
                response.raise_for_status()
                data = response.json()
                return [item["embedding"] for item in data.get("data", [])]
        except Exception as exc:
            raise EmbeddingProviderError(
                f"OpenAI embedding request failed: {exc}"
            ) from exc
