from typing import List
from app.parser.semantic_parser import SemanticParser
from app.rag.ingestion.pipeline import IngestionPipeline
from app.rag.chunker import SmartChunker
from app.rag.embeddings.provider import EmbeddingProvider
from app.rag.vector_store import VectorStore
from app.core.document import Document
from app.core.chunk import Chunk
from app.services.fingerprint_service import FingerprintService
from app.services.manifest_service import ManifestService
from app.knowledge.index_manager import IndexManager
from app.connectors.notion.loader import NotionLoader
from app.core.errors import EmbeddingProviderError, ParserError, VectorStoreError


class IndexingService:
    def __init__(
        self,
        loader: NotionLoader,
        parser: SemanticParser,
        pipeline: IngestionPipeline,
        chunker: SmartChunker,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        fingerprint_service: FingerprintService,
        manifest_service: ManifestService,
        index_manager: IndexManager,
    ):
        self.loader = loader
        self.parser = parser
        self.pipeline = pipeline
        self.chunker = chunker
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.fingerprint_service = fingerprint_service
        self.manifest_service = manifest_service
        self.index_manager = index_manager

    def index_project(self, page_id: str) -> List[str]:
        tree = self.loader.load_page(page_id)
        raw_documents = self.parser.parse(tree)
        documents = self.pipeline.run(raw_documents)

        for document in documents:
            self.fingerprint_service.compute(document)

        candidates = self.index_manager.documents_to_reindex(documents)
        if not candidates:
            return []

        chunks = self.chunker.chunk(candidates)
        try:
            vectors = self.embedding_provider.embed_chunks(chunks)
        except Exception as exc:
            raise EmbeddingProviderError(
                "No fue posible generar embeddings para los chunks."
            ) from exc

        indexed_ids: List[str] = []
        for chunk, vector in zip(chunks, vectors):
            metadata = {
                **chunk.metadata,
                "path": chunk.path,
                "breadcrumbs": chunk.breadcrumbs,
                "document_id": chunk.document_id,
                "text": chunk.text,
            }
            try:
                self.vector_store.add(chunk.id, vector, metadata)
            except Exception as exc:
                raise VectorStoreError("Error al agregar vector a Chroma.") from exc
            indexed_ids.append(chunk.id)

        self.index_manager.record_chunks(chunks)
        return indexed_ids

    def index_documents(self, documents: List[Document]) -> List[str]:
        for document in documents:
            self.fingerprint_service.compute(document)

        candidates = self.index_manager.documents_to_reindex(documents)
        if not candidates:
            return []

        chunks = self.chunker.chunk(candidates)
        try:
            vectors = self.embedding_provider.embed_chunks(chunks)
        except Exception as exc:
            raise EmbeddingProviderError(
                "No fue posible generar embeddings para los chunks." 
            ) from exc

        indexed_ids: List[str] = []
        for chunk, vector in zip(chunks, vectors):
            metadata = {
                **chunk.metadata,
                "path": chunk.path,
                "breadcrumbs": chunk.breadcrumbs,
                "document_id": chunk.document_id,
                "text": chunk.text,
            }
            try:
                self.vector_store.add(chunk.id, vector, metadata)
            except Exception as exc:
                raise VectorStoreError("Error al agregar vector a Chroma.") from exc
            indexed_ids.append(chunk.id)

        self.index_manager.record_chunks(chunks)
        return indexed_ids
