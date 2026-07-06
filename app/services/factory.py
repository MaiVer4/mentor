from dataclasses import dataclass
from typing import List

from app.config.settings import Settings
from app.core.errors import ConfigurationError
from app.knowledge.builders.prompt_builder import PromptBuilder
from app.knowledge.engine import KnowledgeEngine
from app.knowledge.index_manager import IndexManager
from app.knowledge.rankers.context import ContextRanker
from app.knowledge.retrievers.vector import VectorRetriever
from app.parser.semantic_parser import SemanticParser
from app.rag.chunker import SmartChunker
from app.rag.embeddings.openrouter import OpenRouterEmbeddingProvider
from app.rag.embeddings.sentence_transformers import SentenceTransformersEmbeddingProvider
from app.rag.embeddings.dummy import DummyEmbeddingProvider
from app.rag.embeddings.ollama import OllamaEmbeddingProvider
from app.rag.embeddings.provider import EmbeddingProvider, FallbackEmbeddingProvider
from app.rag.ingestion.pipeline import IngestionPipeline
from app.rag.vectorstores.chroma_store import ChromaVectorStore
from app.services.indexing_service import IndexingService
from app.services.manifest_service import ManifestService
from app.services.fingerprint_service import FingerprintService
from app.connectors.notion.loader import NotionLoader
from app.services.query_service import QueryService


@dataclass
class ServiceContainer:
    settings: Settings
    embedding_provider: EmbeddingProvider
    vector_store: ChromaVectorStore
    prompt_builder: PromptBuilder
    query_service: QueryService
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
        if not settings.openrouter_api_key:
            raise ConfigurationError(
                "OPENROUTER_API_KEY is required when embedding_provider=ollama."
            )
        order = [
            OllamaEmbeddingProvider(api_key=settings.openrouter_api_key),
            SentenceTransformersEmbeddingProvider(model_name=settings.local_embedding_model),
            DummyEmbeddingProvider(),
        ]
    elif provider_type == "auto":
        order = [SentenceTransformersEmbeddingProvider(model_name=settings.local_embedding_model)]
        if settings.openrouter_api_key and settings.openrouter_embeddings_url:
            order.append(
                OpenRouterEmbeddingProvider(
                    api_key=settings.openrouter_api_key,
                    endpoint=settings.openrouter_embeddings_url,
                    model=settings.openrouter_embedding_model,
                )
            )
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
    return PromptBuilder()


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
    indexing_service = IndexingService(
        loader=NotionLoader(settings.notion_api_key),
        parser=SemanticParser(),
        pipeline=IngestionPipeline(),
        chunker=SmartChunker(),
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        fingerprint_service=fingerprint_service,
        manifest_service=manifest_service,
        index_manager=index_manager,
    )

    query_service = QueryService(
        engine=KnowledgeEngine([
            VectorRetriever(vector_store=vector_store, embedding_provider=embedding_provider)
        ], ContextRanker()),
        prompt_builder=prompt_builder,
    )

    return ServiceContainer(
        settings=settings,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        prompt_builder=prompt_builder,
        query_service=query_service,
        indexing_service=indexing_service,
        manifest_service=manifest_service,
        fingerprint_service=fingerprint_service,
        index_manager=index_manager,
    )
