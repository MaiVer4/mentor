import os
from typing import Sequence, Dict, Any
from app.core.chunk import Chunk
from ..vector_store import VectorStore


class ChromaVectorStore(VectorStore):
    def __init__(
        self,
        persist_directory: str,
        collection_name: str = "mentor_ia",
        chroma_db_impl: str = "duckdb+parquet",
    ):
        os.makedirs(persist_directory, exist_ok=True)
        try:
            import chromadb
        except ImportError as exc:
            raise ImportError(
                "chromadb is required for ChromaVectorStore. Install it with `pip install chromadb`."
            ) from exc

        # Use PersistentClient for Chroma 1.5.9 (avoid legacy config)
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add(self, chunk_id: str, vector: Sequence[float], metadata: Dict[str, Any]) -> None:
        self.collection.upsert(
            ids=[chunk_id],
            embeddings=[vector],
            metadatas=[metadata],
            documents=[metadata.get("text", "")],
        )
        # PersistentClient persists automatically; no explicit persist() call

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int = 5,
        filters: Dict[str, Any] | None = None,
    ) -> Sequence[Dict[str, Any]]:
        query = self.collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            where=(filters if filters else None),
            include=["metadatas", "documents", "distances", "data"],
        )
        results = []
        if not query:
            return results

        # New Chroma response may return a 'data' field with structured items.
        if "data" in query and query.get("data"):
            items = query.get("data", [[]])[0]
            for item in items:
                chunk_id = item.get("id")
                text = item.get("document") or item.get("documents")
                metadata = item.get("metadata") or {}
                distance = item.get("distance") or None
                score = 1.0 - float(distance) if distance is not None else 0.0
                results.append({"id": chunk_id, "text": text, "metadata": metadata or {}, "score": score})
            return results

        # Fallback to older shape
        ids = query.get("ids", [[]])[0]
        docs = query.get("documents", [[]])[0]
        metadatas = query.get("metadatas", [[]])[0]
        distances = query.get("distances", [[]])[0]

        for chunk_id, text, metadata, distance in zip(ids, docs, metadatas, distances):
            score = 1.0 - float(distance) if distance is not None else 0.0
            results.append({"id": chunk_id, "text": text, "metadata": metadata or {}, "score": score})
        return results

    def delete(self, chunk_id: str) -> None:
        self.collection.delete(ids=[chunk_id])
        # PersistentClient persists automatically; no explicit persist() call

    def count(self) -> int:
        return self.collection.count()
