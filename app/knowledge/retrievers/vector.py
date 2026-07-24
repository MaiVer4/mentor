"""Vector (dense) retriever using ChromaDB."""

from typing import List

from app.core.chunk import Chunk
from app.core.query import Query
from app.core.metadata import normalize_breadcrumbs
from app.core.interfaces.embedding_provider import EmbeddingProvider
from app.core.interfaces.vector_store import VectorStore
from app.core.interfaces.retriever import BaseRetriever


class VectorRetriever(BaseRetriever):
    """Dense retriever that embeds the query and searches the vector store.

    Breadcrumbs are normalised to ``List[str]`` regardless of how Chroma has
    serialised them (it may return a string repr of the list).
    """

    def __init__(self, vector_store: VectorStore, embedding_provider: EmbeddingProvider):
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider

    def retrieve(self, query: Query) -> List[Chunk]:
        query_text = query.normalized_text()
        if not query_text:
            return []
        query_vector = self.embedding_provider.embed_text(query_text)
        if not query_vector:
            return []
        raw_results = self.vector_store.search(
            query_vector,
            top_k=query.max_results,
            filters=None,  # Soft-filtering is handled downstream in ContextRanker
        )
        return [self._build_chunk(item) for item in raw_results]


    def _build_chunk(self, item: dict) -> Chunk:
        metadata = dict(item.get("metadata", {}) or {})
        if "score" in item:
            # Preserve the original semantic (cosine) score in two keys:
            # - "dense_score": never overwritten downstream, for diagnostics
            # - "score": the working score field used by the rest of the pipeline
            metadata["score"] = item["score"]
            metadata["dense_score"] = item["score"]

        # Chroma serialises breadcrumbs as a string repr of a list.
        # normalize_breadcrumbs() handles str, list, tuple, None, repr-of-list.
        raw_breadcrumbs = item.get("breadcrumbs", metadata.get("breadcrumbs"))
        breadcrumbs: List[str] = normalize_breadcrumbs(raw_breadcrumbs)

        return Chunk(
            id=item.get("id", ""),
            document_id=item.get("document_id", metadata.get("document_id", "")),
            text=item.get("text", metadata.get("text", "")) or "",
            path=item.get("path", metadata.get("path", "ROOT")) or "ROOT",
            breadcrumbs=breadcrumbs,
            metadata=metadata,
        )
