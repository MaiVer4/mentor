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
