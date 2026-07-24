from typing import Optional
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict
from app.config.network import force_ipv4_addresses

# Execute IPv4 monkey-patch at load time to prefer IPv4.
force_ipv4_addresses()


class NotionSettings(BaseModel):
    notion_api_key: Optional[str] = None
    notion_page_id: Optional[str] = None


class EmbeddingSettings(BaseModel):
    embedding_provider: str = "auto"  # auto, openrouter, openai, ollama, sentence_transformers, dummy
    local_embedding_model: str = "all-MiniLM-L6-v2"
    use_dummy_embeddings: bool = False
    openrouter_embeddings_url: str = "https://openrouter.ai/api/v1/embeddings"
    openrouter_embedding_model: str = "openai/text-embedding-3-small"
    openai_embeddings_url: str = "https://api.openai.com/v1/embeddings"
    openai_embedding_model: str = "text-embedding-3-small"
    ollama_endpoint: str = "http://localhost:11434"
    ollama_embedding_model: str = "nomic-embed-text"


class LLMSettings(BaseModel):
    openrouter_api_key: Optional[str] = None
    openrouter_chat_url: str = "https://openrouter.ai/api/v1/chat/completions"
    openrouter_chat_model: str = "openai/gpt-4o-mini"
    openai_api_key: Optional[str] = None


class VectorStoreSettings(BaseModel):
    chroma_directory: str = "storage/chroma"
    chroma_collection_name: str = "mentor_ia"
    chroma_db_impl: str = "duckdb+parquet"
    vector_store: str = "chroma"


class StorageSettings(BaseModel):
    storage_manifest_path: str = "storage/manifest.json"
    evaluation_report_path: str = "storage/evaluation_report.json"
    observability_log_path: str = "storage/observability.json"


class ChunkerSettings(BaseModel):
    chunk_max_tokens: int = 400
    chunk_overlap: int = 60
    chunk_min_tokens: int = 40  # minimum tokens per chunk to avoid heading-only fragments
    template_quality_threshold: float = 0.35  # quality score below which a doc is treated as template


class PromptSettings(BaseModel):
    prompt_max_context_chars: int = 4000  # fit prompt tokens limit under low credit accounts


class RerankerSettings(BaseModel):
    use_local_reranker: bool = False  # Set to True to enable sentence-transformers cross-encoder
    local_reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class FeatureFlags(BaseModel):
    use_multi_query: bool = True
    use_hyde: bool = True
    use_self_query: bool = True
    use_adaptive_top_k: bool = True
    use_semantic_cache: bool = False
    semantic_cache_path: str = "storage/semantic_cache.json"
    semantic_cache_threshold: float = 0.85


class RankerSettings(BaseModel):
    # Context ranker weights (used by ContextRanker to score retrieved chunks)
    ranker_weight_section: float = 25.0
    ranker_weight_actor: float = 20.0
    ranker_weight_module: float = 18.0
    ranker_weight_scrum_phase: float = 16.0
    ranker_weight_generic: float = 15.0
    ranker_weight_breadcrumb: float = 8.0
    ranker_weight_hierarchy: float = 10.0
    ranker_weight_partial_match: float = 0.5  # multiplier applied to partial-match bonus


class Settings(
    BaseSettings,
    NotionSettings,
    EmbeddingSettings,
    LLMSettings,
    VectorStoreSettings,
    StorageSettings,
    ChunkerSettings,
    PromptSettings,
    RerankerSettings,
    FeatureFlags,
    RankerSettings,
):
    """System-wide configuration settings with nested domain subclass structure.
    
    Loads configuration from environment variables (case-insensitive) and fallback .env file.
    """
    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False, extra="ignore")
