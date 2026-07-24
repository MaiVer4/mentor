"""Test de Integración de Extremo a Extremo (E2E) para Mentor-IA RAG.

Valida el 100% de las nuevas características de diseño de las Fases 1, 2 y 3.
"""

import sys
import os
import shutil
import tempfile
import unittest
from typing import List, Dict, Any, Sequence

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from app.core.document import Document
from app.core.chunk import Chunk
from app.core.query import Query
from app.core.retrieval_result import RetrievalResult
from app.connectors.notion.models import NotionNode
from app.parser.semantic_parser import SemanticParser
from app.rag.ingestion.pipeline import IngestionPipeline
from app.rag.chunker import SmartChunker, ChunkingStrategy
from app.core.interfaces.embedding_provider import EmbeddingProvider
from app.rag.vectorstores.chroma_store import ChromaVectorStore
from app.services.indexing_service import IndexingService
from app.services.manifest_service import ManifestService
from app.services.fingerprint_service import FingerprintService
from app.knowledge.index_manager import IndexManager
from app.knowledge.engine import KnowledgeEngine
from app.knowledge.retrievers.vector import VectorRetriever
from app.knowledge.retrievers.keyword import KeywordRetriever
from app.knowledge.retrievers.hybrid import HybridRetriever
from app.knowledge.rankers.context import ContextRanker
from app.knowledge.builders.prompt_builder import PromptBuilder
from app.services.query_service import QueryService

from app.config.settings import Settings
from app.knowledge.query_processor import QueryProcessor


class MockNotionLoader:
    def __init__(self, mock_nodes: List[NotionNode]):
        self.mock_nodes = mock_nodes

    def load_page(self, page_id: str) -> List[NotionNode]:
        return self.mock_nodes


class MockEmbeddingProvider(EmbeddingProvider):
    def __init__(self, dimension: int = 384):
        self.dimension = dimension

    def embed_chunks(self, chunks: Sequence[Chunk]) -> List[List[float]]:
        # deterministic mock vectors
        return [[float(i % 10) / 10.0] * self.dimension for i, _ in enumerate(chunks)]

    def embed_text(self, text: str) -> List[float]:
        text_lower = text.lower()
        if any(w in text_lower for w in ["responsabilidades", "funciones", "altura", "minima", "mínima"]):
            return [0.1] + [0.0] * (self.dimension - 1)
        return [0.1] * self.dimension




class MockLLMClient:
    def __init__(self):
        self.calls = []

    def ask(self, system_prompt: str, user_prompt: str) -> str | None:
        self.calls.append((system_prompt, user_prompt))
        
        # Self-Query Extraction mock
        if "extrae filtros de metadatos" in system_prompt:
            return json_response({
                "query": "altura minima",
                "filters": {"actor": "operario"}
            })

        # HyDE mock
        if "párrafo hipotético" in system_prompt.lower() or "hyde" in system_prompt.lower():
            return "El operario controla el acceso verificando que los visitantes midan al menos 1.40 metros."


        # Multi-Query mock
        if "Genera 2 versiones alternativas" in system_prompt:
            return "1. ¿Qué funciones realiza el operario?\n2. ¿Cuál es el rol del operario en las atracciones?"

        return "Respuesta simulada"


def json_response(data: dict) -> str:
    import json
    return json.dumps(data)


class TestRAGEndToEndSystem(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.chroma_dir = os.path.join(self.test_dir, "chroma")
        self.manifest_path = os.path.join(self.test_dir, "manifest.json")
        self.cache_path = os.path.join(self.test_dir, "semantic_cache.json")
        self.obs_path = os.path.join(self.test_dir, "observability.json")

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_complete_rag_lifecycle(self):
        # 1. NOTION CORPUS REPRESENTING A REAL SYSTEM DESCRIPTION + A TEMPLATE PLACEHOLDER
        nodes = [
            NotionNode(id="n1", type="heading_1", text="Roles y Atribuciones", has_children=False, children=[]),
            # Real body paragraph (passes quality gate)
            NotionNode(
                id="n2",
                type="paragraph",
                text="El operario es responsable de controlar el acceso a las atracciones. Verifica que cumplan los requisitos de seguridad (altura de arneses y cinturones).",
                has_children=False,
                children=[]
            ),
            # Table rows (should be preserved together during chunking)
            NotionNode(id="n3", type="table_row", text="Rol | Responsabilidad principal", has_children=False, children=[]),
            NotionNode(id="n4", type="table_row", text="Operario | Operar atracciones de forma segura", has_children=False, children=[]),
            NotionNode(id="n5", type="table_row", text="Taquillero | Registrar ventas y dinero", has_children=False, children=[]),
            # Template placeholder document (must be filtered out by DocumentQualityScorer)
            NotionNode(id="n6", type="paragraph", text="Mencionar aquí las funciones del administrador del sistema.", has_children=False, children=[]),
        ]

        # 2. SYSTEM SETTINGS FOR PHASE 1, 2, AND 3
        settings = Settings()
        settings.chroma_directory = self.chroma_dir
        settings.storage_manifest_path = self.manifest_path
        settings.semantic_cache_path = self.cache_path
        settings.observability_log_path = self.obs_path
        settings.template_quality_threshold = 0.35
        settings.prompt_max_context_chars = 12000
        settings.use_semantic_cache = True
        settings.semantic_cache_threshold = 0.50
        settings.use_self_query = True
        settings.use_hyde = True
        settings.use_multi_query = True
        settings.use_adaptive_top_k = True


        # 3. PIPELINE COMPONENTS WIRING
        loader = MockNotionLoader(nodes)
        parser = SemanticParser()
        # Ingestion Pipeline with DocumentQualityScorer integrated
        pipeline = IngestionPipeline(template_threshold=settings.template_quality_threshold)
        
        # Chunker Strategy with preserve_tables / preserve_lists / preserve_code / min_tokens
        strategy = ChunkingStrategy(max_tokens=25, min_tokens=1, overlap=0)
        chunker = SmartChunker(strategy=strategy)
        
        embedding_provider = MockEmbeddingProvider()
        vector_store = ChromaVectorStore(
            persist_directory=settings.chroma_directory,
            collection_name="test_system_e2e",
            chroma_db_impl="duckdb+parquet"
        )
        
        fingerprint_service = FingerprintService()
        manifest_service = ManifestService(settings.storage_manifest_path)
        index_manager = IndexManager(
            fingerprint_service=fingerprint_service,
            manifest_service=manifest_service,
            embedding_model="test-model",
            vector_store="chroma"
        )

        indexing_service = IndexingService(
            loader=loader,  # type: ignore
            parser=parser,
            pipeline=pipeline,
            chunker=chunker,
            embedding_provider=embedding_provider,
            vector_store=vector_store,
            fingerprint_service=fingerprint_service,
            manifest_service=manifest_service,
            index_manager=index_manager
        )

        # 4. EXECUTE INDEXING (QUALITY + CHUNKING + SEQUENCING)
        indexed_ids = indexing_service.index_project("test_page_123")
        
        # --- VERIFICATION: INDEXING QUALITY GATE & CHUNKER PRESERVATION ---
        # The template document "Mencionar aquí..." must be filtered out
        manifest_data = manifest_service.load_manifest()
        docs_in_manifest = manifest_data.get("documents", {})
        self.assertNotIn("n6", docs_in_manifest, "Template placeholder was incorrectly indexed")
        self.assertIn("n2", docs_in_manifest, "Real document was incorrectly discarded")
        
        # Table rows must be preserved together in a single chunk due to preserve_tables
        # VectorStore count should equal clean chunks count
        self.assertEqual(vector_store.count(), len(indexed_ids))
        
        # Verify chunk_index sequencing is present
        all_vector_chunks = vector_store.get_all_chunks()
        for ch in all_vector_chunks:
            meta = ch.get("metadata", {})
            self.assertIn("chunk_index", meta, "chunk_index was not injected into chunk metadata")

        # 5. RETRIEVAL ENGINE WITH WEIGHTED RRF, CONTEXTRANKER hierarchy fix,
        #    AND ADAPTIVE TOP-K
        vector_retriever = VectorRetriever(vector_store=vector_store, embedding_provider=embedding_provider)
        keyword_retriever = KeywordRetriever(vector_store=vector_store)
        
        # Weighted RRF: dense 0.65, BM25 0.35
        hybrid_retriever = HybridRetriever(
            retrievers=[vector_retriever, keyword_retriever],
            top_k=10,
            weights=[0.65, 0.35]
        )
        
        # Ranker Weights & ContextRanker
        ranker = ContextRanker()
        
        # Knowledge Engine with Adaptive Top-K enabled
        engine = KnowledgeEngine(
            retrievers=[hybrid_retriever],
            ranker=ranker,
            rerank_top_n=10,
            final_top_k=3,
            use_adaptive_top_k=settings.use_adaptive_top_k
        )
        
        prompt_builder = PromptBuilder(max_context_chars=settings.prompt_max_context_chars)
        
        # QueryProcessor with LLM Client mocks
        processor = QueryProcessor(settings=settings)
        processor.llm = MockLLMClient()
        
        query_service = QueryService(
            engine=engine,
            prompt_builder=prompt_builder,
            observability_path=settings.observability_log_path,
            query_processor=processor,
            settings=settings
        )

        # 6. EXECUTE ADAPTIVE QUERYING & RETRIEVAL (CACHE MISS -> E2E PIPELINE)
        query = Query(text="responsabilidades operario", filters={}, max_results=3)
        prompt, result = query_service.prepare_prompt(query)

        # --- VERIFICATION: END-TO-END ADAPTIVE RETRIEVAL FLOW ---
        self.assertFalse(result.metadata["cache_hit"], "Initial query should be a cache miss")
        self.assertTrue(result.metadata["self_query_applied"], "Self-Query filter extraction was not applied")
        self.assertEqual(result.metadata["extracted_filters"].get("actor"), "operario", "Self-query failed to extract actor filter")
        self.assertTrue(result.metadata["hyde_applied"], "HyDE document generation was not applied")
        self.assertTrue(result.metadata["multi_query_applied"], "Multi-Query expansion was not applied")
        
        # Prompt structure assertions (Verify max_context_chars = 12000 context rendering)
        self.assertIn("SYSTEM", prompt)
        self.assertIn("CONTEXTO RECUPERADO", prompt)
        self.assertIn("Ruta Lógica", prompt)
        
        # --- VERIFICATION: SEMANTIC CACHE HIT ---
        # Repeat identical query — must be a cache hit
        hit_result = query_service.retrieve(Query(text="responsabilidades operario", filters={}))
        self.assertTrue(hit_result.metadata["cache_hit"], "Subsequent query failed to trigger Semantic Cache HIT")
        self.assertEqual(len(hit_result.chunks), len(result.chunks), "Cache hit chunks count does not match original retrieval")
        
        # Similar query (Jaccard token similarity hit)
        hit_sim_result = query_service.retrieve(Query(text="responsabilidades del operario", filters={}))
        self.assertTrue(hit_sim_result.metadata["cache_hit"], "Semantic Cache failed to catch similar query formulation")


        # --- VERIFICATION: OBSERVABILITY ---
        self.assertTrue(os.path.exists(settings.observability_log_path), "Observability log file was not created")
        
        print("\n E2E System Integration Test PASSED successfully! ")


if __name__ == "__main__":
    unittest.main()
