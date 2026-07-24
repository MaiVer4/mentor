from typing import List
from app.parser.semantic_parser import SemanticParser
from app.rag.ingestion.pipeline import IngestionPipeline
from app.rag.chunker import SmartChunker
from app.core.interfaces.embedding_provider import EmbeddingProvider
from app.core.interfaces.vector_store import VectorStore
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
        import time
        from app.logger import get_logger
        logger = get_logger("indexing_service")

        logger.info(f"Iniciando indexación del proyecto para la página Notion: {page_id}")
        
        # 1. Carga Notion
        t0 = time.perf_counter()
        tree = self.loader.load_page(page_id)
        t_load = (time.perf_counter() - t0) * 1000
        logger.info(f"[MÉTRICA] Carga de Notion: {t_load:.2f} ms | Nodos obtenidos: {len(tree)}")

        # 2. Parseo Semántico
        t0 = time.perf_counter()
        raw_documents = self.parser.parse(tree)
        t_parse = (time.perf_counter() - t0) * 1000
        logger.info(f"[MÉTRICA] Parseo semántico: {t_parse:.2f} ms | Documentos planos: {len(raw_documents)}")

        # 3. Ingesta
        t0 = time.perf_counter()
        documents = self.pipeline.run(raw_documents)
        t_pipeline = (time.perf_counter() - t0) * 1000
        logger.info(f"[MÉTRICA] Pipeline de ingesta: {t_pipeline:.2f} ms | Documentos enriquecidos: {len(documents)}")

        # 4. Fingerprint e Index Manager
        t0 = time.perf_counter()
        for document in documents:
            self.fingerprint_service.compute(document)
        candidates = self.index_manager.documents_to_reindex(documents)
        t_manager = (time.perf_counter() - t0) * 1000
        logger.info(f"[MÉTRICA] Gestión de reindexación: {t_manager:.2f} ms | Candidatos a reindexar: {len(candidates)}")

        indexed_ids = self._index_candidates(candidates, documents, logger)
        
        total_time = t_load + t_parse + t_pipeline + t_manager
        logger.info(f"Indexación finalizada. Total chunks: {len(indexed_ids)}")
        return indexed_ids

    def index_documents(self, documents: List[Document]) -> List[str]:
        import time
        from app.logger import get_logger
        logger = get_logger("indexing_service")

        logger.info(f"Iniciando indexación directa de {len(documents)} documentos")

        # 1. Fingerprint e Index Manager
        t0 = time.perf_counter()
        for document in documents:
            self.fingerprint_service.compute(document)
        candidates = self.index_manager.documents_to_reindex(documents)
        t_manager = (time.perf_counter() - t0) * 1000
        logger.info(f"[MÉTRICA] Gestión de reindexación: {t_manager:.2f} ms | Candidatos a reindexar: {len(candidates)}")

        if not candidates:
            logger.info("No hay cambios detectados. Indexación omitida.")
            return []

        indexed_ids = self._index_candidates(candidates, documents, logger)

        logger.info(f"Indexación directa finalizada. Total chunks: {len(indexed_ids)}")
        return indexed_ids

    def _index_candidates(self, candidates: List[Document], all_documents: List[Document], logger) -> List[str]:
        import time
        # 1. Chunker
        t0 = time.perf_counter()
        chunks = self.chunker.chunk(candidates)
        t_chunk = (time.perf_counter() - t0) * 1000
        logger.info(f"[MÉTRICA] Segmentación (Smart Chunker): {t_chunk:.2f} ms | Chunks creados: {len(chunks)}")

        # 1b. Sanitize: drop empty or near-empty chunks
        before_sanitize = len(chunks)
        chunks = [c for c in chunks if c.text and len(c.text.strip()) >= 10]
        dropped = before_sanitize - len(chunks)
        if dropped:
            logger.info(f"[SANITIZE] Descartados {dropped} chunks vacíos o demasiado pequeños.")

        # 2. Embeddings
        t0 = time.perf_counter()
        try:
            vectors = self.embedding_provider.embed_chunks(chunks)
        except Exception as exc:
            raise EmbeddingProviderError(
                "No fue posible generar embeddings para los chunks."
            ) from exc
        t_embed = (time.perf_counter() - t0) * 1000
        logger.info(f"[MÉTRICA] Generación de embeddings: {t_embed:.2f} ms | Proveedor: {type(self.embedding_provider).__name__}")

        # 3. Persistencia
        t0 = time.perf_counter()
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

        self.index_manager.record_chunks(chunks, all_documents)
        t_vector = (time.perf_counter() - t0) * 1000
        logger.info(f"[MÉTRICA] Persistencia en Chroma: {t_vector:.2f} ms | Vectores agregados: {len(indexed_ids)}")

        return indexed_ids

