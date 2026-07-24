from __future__ import annotations

class MentorIAError(Exception):
    """Base exception for Mentor-IA domain errors."""


class EmbeddingProviderError(MentorIAError):
    """Raised when an embedding provider cannot complete a request."""


class OpenRouterError(EmbeddingProviderError):
    """Raised when OpenRouter returns an unexpected response or invalid payload."""


class VectorStoreError(MentorIAError):
    """Raised when the vector store has an unexpected failure."""


class ParserError(MentorIAError):
    """Raised when document parsing or conversion fails."""


class ConfigurationError(MentorIAError):
    """Raised when settings are invalid or required configuration is missing."""


class OpenRouterEndpointIncorrectoError(OpenRouterError):
    """Lanzada cuando el endpoint de OpenRouter es incorrecto (retorna HTML en vez de JSON)."""


class OpenRouterModeloInexistenteError(OpenRouterError):
    """Lanzada cuando el modelo especificado no existe o no está disponible en OpenRouter."""


class OpenRouterRespuestaHtmlError(OpenRouterError):
    """Lanzada cuando la respuesta no es de tipo JSON (por ejemplo, HTML)."""


class OpenRouterRespuestaVaciaError(OpenRouterError):
    """Lanzada cuando la respuesta JSON de OpenRouter está vacía o carece de datos esperados."""


class OpenRouterJsonInvalidoError(OpenRouterError):
    """Lanzada cuando no se puede decodificar la respuesta como JSON."""


class OpenRouterTimeoutError(OpenRouterError):
    """Lanzada cuando la petición a OpenRouter excede el tiempo límite."""


class OpenRouterConexionRechazadaError(OpenRouterError):
    """Lanzada cuando no se puede conectar al servidor de OpenRouter."""


class OpenRouterApiKeyInvalidaError(OpenRouterError):
    """Lanzada cuando las credenciales (API Key) son inválidas (HTTP 401)."""


class OpenRouterCuotaAgotadaError(OpenRouterError):
    """Lanzada cuando no hay saldo/cuota suficiente (HTTP 402 o respuesta de saldo)."""


class OpenRouterRateLimitError(OpenRouterError):
    """Lanzada cuando se supera el límite de peticiones (HTTP 429)."""
