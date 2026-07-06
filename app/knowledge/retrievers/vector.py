from typing import List
from app.core.query import Query
from app.core.chunk import Chunk
from app.rag.embeddings.provider import EmbeddingProvider
from app.rag.vector_store import VectorStore
from .base import BaseRetriever


class VectorRetriever(BaseRetriever):
    def __init__(self, vector_store: VectorStore, embedding_provider: EmbeddingProvider):
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider

    def retrieve(self, query: Query) -> List[Chunk]:
        query_vector = self.embedding_provider.embed_text(query.normalized_text())
        raw_results = self.vector_store.search(
            query_vector,
            top_k=query.max_results,
            filters=query.filters,
        )
        return [self._build_chunk(item) for item in raw_results]

    def _build_chunk(self, item: dict) -> Chunk:
        metadata = item.get("metadata", {}) or {}
        if "score" in item:
            metadata = {**metadata, "score": item["score"]}
        return Chunk(
            id=item.get("id", ""),
            document_id=item.get("document_id", metadata.get("document_id", "")),
            text=item.get("text", metadata.get("text", "")) or "",
            path=item.get("path", metadata.get("path", "ROOT")) or "ROOT",
            breadcrumbs=item.get("breadcrumbs", metadata.get("breadcrumbs", [])) or [],
            metadata=metadata,
        )
