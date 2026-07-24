import unittest
import shutil
import tempfile
import os
from typing import Sequence, List, Dict, Any

from app.core.document import Document
from app.core.chunk import Chunk
from app.core.query import Query
from app.core.retrieval_result import RetrievalResult
from app.connectors.notion.models import NotionNode
from app.parser.semantic_parser import SemanticParser
from app.rag.ingestion.pipeline import IngestionPipeline
from app.rag.chunker import SmartChunker
from app.core.interfaces.embedding_provider import EmbeddingProvider
from app.rag.vectorstores.chroma_store import ChromaVectorStore
from app.services.indexing_service import IndexingService
from app.services.manifest_service import ManifestService
from app.services.fingerprint_service import FingerprintService
from app.knowledge.index_manager import IndexManager
from app.knowledge.engine import KnowledgeEngine
from app.knowledge.retrievers.vector import VectorRetriever
from app.knowledge.rankers.context import ContextRanker
from app.knowledge.builders.prompt_builder import PromptBuilder
from app.services.query_service import QueryService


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
        return [[0.1] * self.dimension for _ in chunks]

    def embed_text(self, text: str) -> List[float]:
        return [0.1] * self.dimension


class TestE2EPipeline(unittest.TestCase):
    def setUp(self):
        # Create temporary directory for storage
        self.test_dir = tempfile.mkdtemp()
        self.chroma_dir = os.path.join(self.test_dir, "chroma")
        self.manifest_path = os.path.join(self.test_dir, "manifest.json")

    def tearDown(self):
        # Cleanup temporary files
        shutil.rmtree(self.test_dir)

    def test_complete_e2e_pipeline(self):
        # 1. Define a mock Notion page hierarchy (NotionNode tree)
        # We define a header block and two text paragraphs as children
        node_header = NotionNode(
            id="block_header_001",
            type="heading_1",
            text="Sección de Operaciones del Parque",
            has_children=False,
            children=[]
        )
        
        node_para1 = NotionNode(
            id="block_para_001",
            type="paragraph",
            text="El operario es responsable de controlar el acceso a las atracciones.",
            has_children=False,
            children=[]
        )

        node_para2 = NotionNode(
            id="block_para_002",
            type="paragraph",
            text="Verifica que los visitantes cumplan con los requisitos de seguridad.",
            has_children=False,
            children=[]
        )

        mock_nodes = [node_header, node_para1, node_para2]
        
        # 2. Instantiate components manually pointing to the temp storage directories
        loader = MockNotionLoader(mock_nodes)
        parser = SemanticParser()
        pipeline = IngestionPipeline()
        chunker = SmartChunker()
        embedding_provider = MockEmbeddingProvider()
        vector_store = ChromaVectorStore(
            persist_directory=self.chroma_dir,
            collection_name="test_e2e_collection",
            chroma_db_impl="duckdb+parquet"
        )
        fingerprint_service = FingerprintService()
        manifest_service = ManifestService(manifest_path=self.manifest_path)
        index_manager = IndexManager(
            fingerprint_service=fingerprint_service,
            manifest_service=manifest_service,
            embedding_model="mock-model",
            vector_store="chroma",
            embedding_dimension=384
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

        # 3. RUN INDEXING PIPELINE
        indexed_chunk_ids = indexing_service.index_project("page_12345")
        
        # 4. ASSERTIONS ON INDEXING RESULT
        self.assertGreater(len(indexed_chunk_ids), 0, "No chunks were indexed")
        
        # Verify Manifest JSON was created and populated
        self.assertTrue(os.path.exists(self.manifest_path), "Manifest was not saved")
        manifest_data = manifest_service.load_manifest()
        self.assertGreater(manifest_data.get("chunks_count", 0), 0, "Manifest has 0 chunks registered")
        self.assertIn("block_header_001", manifest_data.get("documents", {}), "Header block missing from manifest docs")

        # Verify Chroma vector count matches Chroma database records
        chroma_count = vector_store.count()
        self.assertEqual(chroma_count, len(indexed_chunk_ids), "Chroma vector count does not match indexed chunk count")

        # 5. RUN QUERY & RETRIEVAL PIPELINE
        retriever = VectorRetriever(vector_store=vector_store, embedding_provider=embedding_provider)
        ranker = ContextRanker()
        engine = KnowledgeEngine(retrievers=[retriever], ranker=ranker)
        prompt_builder = PromptBuilder()
        
        # Inject mock LLM client to avoid hitting external OpenRouter API in test environment
        from app.knowledge.query_processor import QueryProcessor
        class MockLLMClient:
            def ask(self, system_prompt: str, user_prompt: str) -> str | None:
                import json
                if "extrae filtros" in system_prompt or "self-query" in system_prompt or "JSON" in system_prompt:
                    return json.dumps({
                        "query": "responsabilidades del operario",
                        "filters": {"actor": "operario"}
                    })
                return "Mock response"
        
        processor = QueryProcessor()
        processor.llm = MockLLMClient()
        
        query_service = QueryService(
            engine=engine,
            prompt_builder=prompt_builder,
            query_processor=processor
        )

        # Execute query retrieval
        query = Query(text="responsabilidades del operario", filters={"actor": "Operario"}, max_results=5)
        prompt, result = query_service.prepare_prompt(query)

        # 6. ASSERTIONS ON RETRIEVAL
        self.assertGreater(len(result.chunks), 0, "No chunks retrieved by query")
        
        # Validate that retrieved chunks contain the expected text content and meta
        retrieved_texts = [chunk.text for chunk in result.chunks]
        self.assertTrue(
            any("operario" in txt.lower() for txt in retrieved_texts), 
            "Query did not retrieve the chunk containing the term 'operario'"
        )

        # Check that prompt structure is assembled correctly
        self.assertIn("SYSTEM", prompt)
        self.assertIn("CONTEXTO", prompt)
        self.assertIn("PREGUNTA", prompt)
        self.assertIn("responsabilidades del operario", prompt)


if __name__ == "__main__":
    unittest.main()
