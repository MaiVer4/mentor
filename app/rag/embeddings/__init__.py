"""Embeddings providers package."""

from app.core.interfaces.embedding_provider import EmbeddingProvider
from .openai import OpenAIEmbeddingProvider
from .openrouter import OpenRouterEmbeddingProvider
from .ollama import OllamaEmbeddingProvider
from .sentence_transformers import SentenceTransformersEmbeddingProvider

__all__ = [
    "EmbeddingProvider",
    "OpenAIEmbeddingProvider",
    "OpenRouterEmbeddingProvider",
    "OllamaEmbeddingProvider",
    "SentenceTransformersEmbeddingProvider",
]
