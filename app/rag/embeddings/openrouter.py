from typing import Sequence, List, Optional

from app.core.chunk import Chunk
from app.core.errors import OpenRouterError
from .provider import EmbeddingProvider


class OpenRouterEmbeddingProvider(EmbeddingProvider):
    def __init__(
        self,
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
        model: str = "text-embedding-3-large",
    ):
        self.api_key = api_key
        self.endpoint = endpoint
        self.model = model

        if not self.api_key:
            raise OpenRouterError("OPENROUTER_API_KEY is required for OpenRouterEmbeddingProvider")
        if not self.endpoint:
            raise OpenRouterError("OPENROUTER_EMBEDDINGS_URL is required for OpenRouterEmbeddingProvider")

    def embed_chunks(self, chunks: Sequence[Chunk]) -> List[List[float]]:
        texts = [chunk.text for chunk in chunks]
        if not texts:
            return []

        response = self._send_request({"model": self.model, "input": texts})
        return [item["embedding"] for item in response.get("data", [])]

    def embed_text(self, text: str) -> List[float]:
        if not text:
            return []

        response = self._send_request({"model": self.model, "input": text})
        data = response.get("data", [])
        if not data:
            return []
        return data[0].get("embedding", [])

    def _send_request(self, payload: dict) -> dict:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Referer": "http://localhost",
            "X-Title": "Mentor IA",
        }

        try:
            import httpx
        except ImportError as exc:
            raise OpenRouterError(
                "httpx is required for OpenRouterEmbeddingProvider. Install it with `pip install httpx`."
            ) from exc

        with httpx.Client(timeout=30) as client:
            try:
                response = client.post(self.endpoint, headers=headers, json=payload)
            except Exception as exc:
                raise OpenRouterError(
                    f"OpenRouter request failed: {exc}. Endpoint={self.endpoint}, model={self.model}"
                ) from exc

            ct = response.headers.get("content-type", "") or ""
            body_snippet = response.text[:500] if response.text else ""

            if response.status_code >= 400:
                raise OpenRouterError(
                    "OpenRouter returned an HTTP error. "
                    f"Status={response.status_code}, endpoint={self.endpoint}, model={self.model}, "
                    f"content_type={ct}, body={body_snippet}"
                )

            if "application/json" not in ct:
                raise OpenRouterError(
                    "OpenRouter returned non-JSON content. Endpoint incorrect or service replied with HTML. "
                    f"Status={response.status_code}, endpoint={self.endpoint}, model={self.model}, "
                    f"content_type={ct}, body={body_snippet}"
                )

            try:
                return response.json()
            except ValueError as exc:
                raise OpenRouterError(
                    "OpenRouter response could not be decoded as JSON. "
                    f"Status={response.status_code}, endpoint={self.endpoint}, model={self.model}, "
                    f"content_type={ct}, body={body_snippet}"
                ) from exc
