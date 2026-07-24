from dataclasses import dataclass
from typing import List

from app.config.settings import Settings
from app.core.errors import ConfigurationError
from app.knowledge.builders.prompt_builder import PromptBuilder
from app.knowledge.engine import KnowledgeEngine
from app.knowledge.index_manager import IndexManager
from app.knowledge.rankers.context import ContextRanker, RankerWeights
from app.knowledge.retrievers.vector import VectorRetriever
from app.knowledge.retrievers.keyword import KeywordRetriever
from app.knowledge.retrievers.hybrid import HybridRetriever
from app.knowledge.rerankers.rerankers import NoOpReranker, LocalCrossEncoderReranker
from app.parser.semantic_parser import SemanticParser
from app.rag.chunker import SmartChunker, ChunkingStrategy
from app.rag.embeddings.openrouter import OpenRouterEmbeddingProvider
from app.rag.embeddings.sentence_transformers import SentenceTransformersEmbeddingProvider
from app.rag.embeddings.dummy import DummyEmbeddingProvider
from app.rag.embeddings.ollama import OllamaEmbeddingProvider
from app.rag.embeddings.openai import OpenAIEmbeddingProvider
from app.core.interfaces.vector_store import VectorStore
from app.core.interfaces.embedding_provider import EmbeddingProvider
from app.rag.embeddings.provider import FallbackEmbeddingProvider
from app.rag.ingestion.pipeline import IngestionPipeline
from app.rag.vectorstores.chroma_store import ChromaVectorStore
from app.services.indexing_service import IndexingService
from app.services.manifest_service import ManifestService
from app.knowledge.query_processor import QueryProcessor
from app.services.fingerprint_service import FingerprintService
from app.connectors.notion.loader import NotionLoader
from app.services.query_service import QueryService
from app.services.chat_service import ChatService
from app.knowledge.llm_client import LLMClient


@dataclass
class ServiceContainer:
    settings: Settings
    embedding_provider: EmbeddingProvider
    vector_store: VectorStore
    prompt_builder: PromptBuilder
    query_service: QueryService
    chat_service: ChatService
    indexing_service: IndexingService
    manifest_service: ManifestService
    fingerprint_service: FingerprintService
    index_manager: IndexManager



def _provider_order(settings: Settings) -> List[EmbeddingProvider]:
    if settings.use_dummy_embeddings:
        return [DummyEmbeddingProvider()]

    provider_type = settings.embedding_provider.lower()
    order: List[EmbeddingProvider] = []

    if provider_type == "dummy":
        order = [DummyEmbeddingProvider()]
    elif provider_type == "sentence_transformers":
        order = [SentenceTransformersEmbeddingProvider(model_name=settings.local_embedding_model)]
    elif provider_type == "openai":
        if not settings.openai_api_key:
            raise ConfigurationError(
                "OPENAI_API_KEY is required when embedding_provider=openai."
            )
        order = [
            OpenAIEmbeddingProvider(
                api_key=settings.openai_api_key,
                endpoint=settings.openai_embeddings_url,
                model=settings.openai_embedding_model,
            ),
            SentenceTransformersEmbeddingProvider(model_name=settings.local_embedding_model),
            DummyEmbeddingProvider(),
        ]
    elif provider_type == "openrouter":
        if not settings.openrouter_api_key or not settings.openrouter_embeddings_url:
            raise ConfigurationError(
                "OPENROUTER_API_KEY and OPENROUTER_EMBEDDINGS_URL are required when embedding_provider=openrouter."
            )
        order = [
            OpenRouterEmbeddingProvider(
                api_key=settings.openrouter_api_key,
                endpoint=settings.openrouter_embeddings_url,
                model=settings.openrouter_embedding_model,
            ),
            SentenceTransformersEmbeddingProvider(model_name=settings.local_embedding_model),
            DummyEmbeddingProvider(),
        ]
    elif provider_type == "ollama":
        order = [
            OllamaEmbeddingProvider(
                endpoint=settings.ollama_endpoint,
                model=settings.ollama_embedding_model,
            ),
            SentenceTransformersEmbeddingProvider(model_name=settings.local_embedding_model),
            DummyEmbeddingProvider(),
        ]
    elif provider_type == "auto":
        if settings.openai_api_key:
            order.append(
                OpenAIEmbeddingProvider(
                    api_key=settings.openai_api_key,
                    endpoint=settings.openai_embeddings_url,
                    model=settings.openai_embedding_model,
                )
            )
        if settings.openrouter_api_key and settings.openrouter_embeddings_url:
            order.append(
                OpenRouterEmbeddingProvider(
                    api_key=settings.openrouter_api_key,
                    endpoint=settings.openrouter_embeddings_url,
                    model=settings.openrouter_embedding_model,
                )
            )
        order.append(SentenceTransformersEmbeddingProvider(model_name=settings.local_embedding_model))
        order.append(DummyEmbeddingProvider())
    else:
        raise ConfigurationError(f"Unsupported embedding provider: {settings.embedding_provider}")

    return order


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    providers = _provider_order(settings)
    if not providers:
        raise ConfigurationError(
            "No embedding providers configured. Revisa la configuración de embedding_provider."
        )
    return FallbackEmbeddingProvider(providers)


def build_vector_store(settings: Settings) -> ChromaVectorStore:
    return ChromaVectorStore(
        persist_directory=settings.chroma_directory,
        collection_name=settings.chroma_collection_name,
        chroma_db_impl=settings.chroma_db_impl,
    )


def build_prompt_builder(settings: Settings) -> PromptBuilder:
    return PromptBuilder(max_context_chars=settings.prompt_max_context_chars)


def build_chunker(settings: Settings) -> SmartChunker:
    strategy = ChunkingStrategy(
        max_tokens=settings.chunk_max_tokens,
        overlap=settings.chunk_overlap,
        min_tokens=settings.chunk_min_tokens,
    )
    return SmartChunker(strategy=strategy)


def build_ranker(settings: Settings) -> ContextRanker:
    weights = RankerWeights.from_settings(settings)
    return ContextRanker(weights=weights)


def build_services(settings: Settings) -> ServiceContainer:
    if not settings.notion_api_key:
        raise ConfigurationError("NOTION_API_KEY is required in Settings.")
    if not settings.notion_page_id:
        raise ConfigurationError("NOTION_PAGE_ID is required in Settings.")

    embedding_provider = build_embedding_provider(settings)
    vector_store = build_vector_store(settings)
    prompt_builder = build_prompt_builder(settings)
    fingerprint_service = FingerprintService()
    manifest_service = ManifestService(settings.storage_manifest_path)
    index_manager = IndexManager(
        fingerprint_service=fingerprint_service,
        manifest_service=manifest_service,
        embedding_model=settings.openrouter_embedding_model,
        vector_store=settings.vector_store,
    )
    chunker = build_chunker(settings)
    indexing_service = IndexingService(
        loader=NotionLoader(settings.notion_api_key),
        parser=SemanticParser(),
        pipeline=IngestionPipeline(
            template_threshold=settings.template_quality_threshold,
        ),
        chunker=chunker,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        fingerprint_service=fingerprint_service,
        manifest_service=manifest_service,
        index_manager=index_manager,
    )

    ranker = build_ranker(settings)
    # Hybrid retrieval: vector (dense) + BM25 (sparse) fused with RRF
    vector_retriever = VectorRetriever(vector_store=vector_store, embedding_provider=embedding_provider)
    keyword_retriever = KeywordRetriever(vector_store=vector_store, top_k=30)
    hybrid_retriever = HybridRetriever(
        retrievers=[vector_retriever, keyword_retriever],
        top_k=30,
        weights=[0.65, 0.35],
    )


    reranker = (
        LocalCrossEncoderReranker(model_name=settings.local_reranker_model)
        if settings.use_local_reranker
        else NoOpReranker()
    )

    llm_client = LLMClient(settings)
    chat_service = ChatService(settings)

    query_service = QueryService(
        engine=KnowledgeEngine(
            retrievers=[hybrid_retriever],
            ranker=ranker,
            reranker=reranker,
            rerank_top_n=30,
            final_top_k=5,
            use_adaptive_top_k=settings.use_adaptive_top_k,
        ),
        prompt_builder=prompt_builder,
        observability_path=settings.observability_log_path,
        query_processor=QueryProcessor(settings=settings, llm=llm_client),
        settings=settings,
    )




    return ServiceContainer(
        settings=settings,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        prompt_builder=prompt_builder,
        query_service=query_service,
        chat_service=chat_service,
        indexing_service=indexing_service,
        manifest_service=manifest_service,
        fingerprint_service=fingerprint_service,
        index_manager=index_manager,
    )
