from datetime import datetime, timezone
from typing import List
from app.core.document import Document
from app.core.chunk import Chunk
from app.core.index_entry import IndexEntry
from app.services.fingerprint_service import FingerprintService
from app.services.manifest_service import ManifestService


class IndexManager:
    def __init__(
        self,
        fingerprint_service: FingerprintService | None = None,
        manifest_service: ManifestService | None = None,
        embedding_model: str = "text-embedding-3-small",
        vector_store: str = "chroma",
        embedding_dimension: int = 1536,
    ):
        self.fingerprint_service = fingerprint_service or FingerprintService()
        self.manifest_service = manifest_service or ManifestService()
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.embedding_dimension = embedding_dimension
        self.manifest = self.manifest_service.load_manifest()

    def documents_to_reindex(self, documents: List[Document]) -> List[Document]:
        candidates: List[Document] = []
        for document in documents:
            fingerprint = document.metadata.get("fingerprint") or self.fingerprint_service.compute(document)
            existing = self.manifest.get("documents", {}).get(document.id)
            if self._document_requires_reindex(document, existing, fingerprint):
                candidates.append(document)
        return candidates

    def _document_requires_reindex(self, document: Document, existing: dict | None, fingerprint: str) -> bool:
        if existing is None:
            return True
        if existing.get("fingerprint") != fingerprint:
            return True
        if existing.get("embedding_model") != self.embedding_model:
            return True
        if existing.get("vector_store") != self.vector_store:
            return True
        return False

    def is_chunk_indexed(self, chunk_id: str, source_hash: str) -> bool:
        chunks = self.manifest.get("chunks", {})
        if chunk_id not in chunks:
            return False
        entry = chunks[chunk_id]
        return (
            entry.get("source_hash") == source_hash
            and entry.get("embedding_model") == self.embedding_model
            and entry.get("vector_store") == self.vector_store
            and entry.get("embedding_dimension") == self.embedding_dimension
        )

    def is_document_indexed(self, document_id: str, source_hash: str) -> bool:
        documents = self.manifest.get("documents", {})
        if document_id not in documents:
            return False
        doc = documents[document_id]
        return (
            doc.get("fingerprint") == source_hash
            and doc.get("embedding_model") == self.embedding_model
            and doc.get("vector_store") == self.vector_store
        )

    def record_chunks(self, chunks: List[Chunk], documents: List[Document] | None = None) -> None:
        documents_map = self.manifest.setdefault("documents", {})
        chunks_map = self.manifest.setdefault("chunks", {})

        if documents:
            for doc in documents:
                fingerprint = doc.metadata.get("fingerprint")
                if fingerprint:
                    documents_map[doc.id] = {
                        "fingerprint": fingerprint,
                        "indexed_at": datetime.now(timezone.utc).isoformat() + "Z",
                        "embedding_model": self.embedding_model,
                        "vector_store": self.vector_store,
                    }

        for chunk in chunks:
            source_hash = chunk.metadata.get("fingerprint", "")
            entry = IndexEntry(
                chunk_id=chunk.id,
                embedding_model=self.embedding_model,
                embedding_dimension=self.embedding_dimension,
                source_hash=source_hash,
                indexed_at=datetime.now(timezone.utc),
                vector_store=self.vector_store,
            )
            chunks_map[chunk.id] = entry.to_dict()
            if chunk.document_id not in documents_map:
                documents_map[chunk.document_id] = {
                    "fingerprint": source_hash,
                    "indexed_at": entry.indexed_at.isoformat() + "Z",
                    "embedding_model": self.embedding_model,
                    "vector_store": self.vector_store,
                }

        self.manifest["documents_count"] = len(documents_map)
        self.manifest["chunks_count"] = len(chunks_map)
        self.manifest["embedding_model"] = self.embedding_model
        self.manifest["vector_store"] = self.vector_store
        self.manifest_service.save_manifest(self.manifest)
