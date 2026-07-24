from typing import Sequence, List, Optional

from app.core.chunk import Chunk
from app.core.errors import (
    OpenRouterError,
    OpenRouterEndpointIncorrectoError,
    OpenRouterModeloInexistenteError,
    OpenRouterRespuestaHtmlError,
    OpenRouterRespuestaVaciaError,
    OpenRouterJsonInvalidoError,
    OpenRouterTimeoutError,
    OpenRouterConexionRechazadaError,
    OpenRouterApiKeyInvalidaError,
    OpenRouterCuotaAgotadaError,
    OpenRouterRateLimitError,
)
from app.core.interfaces.embedding_provider import EmbeddingProvider


class OpenRouterEmbeddingProvider(EmbeddingProvider):
    def __init__(
        self,
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
        model: str = "openai/text-embedding-3-small",
    ):
        self.api_key = api_key
        self.endpoint = endpoint
        self.model = model

        if not self.api_key:
            raise OpenRouterApiKeyInvalidaError("OPENROUTER_API_KEY is required for OpenRouterEmbeddingProvider")
        if not self.endpoint:
            raise OpenRouterEndpointIncorrectoError("OPENROUTER_EMBEDDINGS_URL is required for OpenRouterEmbeddingProvider")

    def embed_chunks(self, chunks: Sequence[Chunk]) -> List[List[float]]:
        texts = [chunk.text for chunk in chunks]
        if not texts:
            return []

        response = self._send_request({"model": self.model, "input": texts})
        data = response.get("data", [])
        if not data:
            raise OpenRouterRespuestaVaciaError("OpenRouter returned empty data for embeddings.")
        return [item["embedding"] for item in data]

    def embed_text(self, text: str) -> List[float]:
        if not text:
            return []

        response = self._send_request({"model": self.model, "input": text})
        data = response.get("data", [])
        if not data:
            raise OpenRouterRespuestaVaciaError("OpenRouter returned empty data for embedding.")
        return data[0].get("embedding", [])

    def _send_request(self, payload: dict) -> dict:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/google/antigravity",
            "Referer": "https://github.com/google/antigravity",
            "X-Title": "Mentor IA",
        }

        try:
            import httpx
        except ImportError as exc:
            raise OpenRouterError(
                "httpx is required for OpenRouterEmbeddingProvider. Install it with `pip install httpx`."
            ) from exc

        # Safe headers helper for logging
        safe_headers = dict(headers)
        if "Authorization" in safe_headers:
            auth_val = safe_headers["Authorization"]
            if auth_val.startswith("Bearer "):
                key = auth_val[7:]
                if len(key) > 8:
                    safe_headers["Authorization"] = f"Bearer {key[:4]}...{key[-4:]}"
                else:
                    safe_headers["Authorization"] = "Bearer [REDACTED]"
            else:
                safe_headers["Authorization"] = "[REDACTED]"

        response = None
        last_exception = None
        for attempt in range(3):
            try:
                with httpx.Client(timeout=30) as client:
                    response = client.post(self.endpoint, headers=headers, json=payload)
                break
            except Exception as exc:
                last_exception = exc
                import time
                import logging
                logger = logging.getLogger("openrouter")
                logger.warning(f"OpenRouter connection attempt {attempt+1} failed with error: {exc}. Retrying...")
                time.sleep(1)
        else:
            import logging
            logger = logging.getLogger("openrouter")
            logger.error(
                f"OpenRouter connection failed after 3 attempts. Endpoint={self.endpoint}, Model={self.model}, Headers={safe_headers}, Payload={payload}, Error={last_exception}"
            )
            raise OpenRouterError(
                f"Failed to connect to OpenRouter after retries: {last_exception}. Endpoint={self.endpoint}, model={self.model}"
            ) from last_exception

        status_code = response.status_code
        content_type = response.headers.get("content-type", "") or ""
        body_snippet = response.text[:500] if response.text else ""

        # Function to log full details when request fails
        def log_failure(err_msg: str):
            import logging
            logger = logging.getLogger("openrouter")
            logger.error(
                f"OpenRouter error: {err_msg}\n"
                f"Endpoint: {self.endpoint}\n"
                f"Model: {self.model}\n"
                f"Headers: {safe_headers}\n"
                f"Payload: {payload}\n"
                f"Status Code: {status_code}\n"
                f"Content-Type: {content_type}\n"
                f"Response Body: {body_snippet}"
            )

        if "text/html" in content_type or body_snippet.strip().startswith("<!DOCTYPE html>"):
            log_failure("HTML response received instead of JSON.")
            # If the user queried the root v1 or missing /api/v1 prefix, raise incorrect endpoint
            if "/api/v1/" not in self.endpoint:
                raise OpenRouterEndpointIncorrectoError(
                    f"OpenRouter returned HTML. Endpoint URL might be incorrect (missing '/api/v1/' prefix?): {self.endpoint}"
                )
            else:
                raise OpenRouterRespuestaHtmlError(
                    f"OpenRouter returned unexpected HTML content: {body_snippet[:100]}"
                )

        if status_code == 401:
            log_failure("Unauthorized API Key.")
            raise OpenRouterApiKeyInvalidaError("OpenRouter API Key is invalid or expired.")
        elif status_code == 402:
            log_failure("Payment required / Insufficient quota.")
            raise OpenRouterCuotaAgotadaError("OpenRouter quota exhausted or insufficient credits.")
        elif status_code == 429:
            log_failure("Rate limit reached.")
            raise OpenRouterRateLimitError("OpenRouter rate limit exceeded. Please try again later.")
        elif status_code >= 400:
            # Check if it's model not found error
            try:
                err_data = response.json()
                err_msg = err_data.get("error", {}).get("message", "")
                if "model" in err_msg.lower() or "not found" in err_msg.lower():
                    log_failure(f"Model error: {err_msg}")
                    raise OpenRouterModeloInexistenteError(f"Model '{self.model}' not found in OpenRouter: {err_msg}")
            except Exception:
                pass
            log_failure("HTTP Error Status.")
            raise OpenRouterError(f"OpenRouter returned HTTP error status {status_code}: {body_snippet}")

        # Success path, process JSON
        try:
            data = response.json()
        except ValueError as exc:
            log_failure("Invalid JSON encoding.")
            raise OpenRouterJsonInvalidoError(
                f"OpenRouter response is not valid JSON: {exc}. Snippet: {body_snippet}"
            ) from exc

        return data
