from typing import Sequence, List
from app.core.chunk import Chunk
from app.core.interfaces.embedding_provider import EmbeddingProvider


class SentenceTransformersEmbeddingProvider(EmbeddingProvider):
    """Embedding provider backed by sentence-transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required for SentenceTransformersEmbeddingProvider. "
                    "Install it with `pip install sentence-transformers`."
                ) from exc

            self._model = SentenceTransformer(self.model_name)

    def embed_chunks(self, chunks: Sequence[Chunk]) -> List[List[float]]:
        self._load_model()
        texts = [chunk.text for chunk in chunks]
        if not texts:
            return []

        embeddings = self._model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        return [embedding.tolist() for embedding in embeddings]

    def embed_text(self, text: str) -> List[float]:
        self._load_model()
        if not text:
            return []

        embedding = self._model.encode(text, show_progress_bar=False, convert_to_numpy=True)
        return embedding.tolist()
